from __future__ import annotations

import operator
import re
import sys
import warnings

from astropy.units import PhysicalType
from typing_extensions import deprecated  # warnings.deprecated is Python >= 3.13
from typing import TYPE_CHECKING, Any, Callable, Literal, TypeAlias

import astropy.units as u
import numpy as np
import pandas as pd
from pandas.api.extensions import (
    ExtensionArray,
    ExtensionDtype,
    ExtensionScalarOpsMixin,
    register_dataframe_accessor,
    register_extension_dtype,
    register_series_accessor,
    take,
)
from pandas.api.indexers import check_array_indexer
from pandas.api.types import is_array_like, is_list_like, is_scalar
from pandas.compat import set_function_name
from pandas.core import nanops
from pandas.core.arraylike import (
    dispatch_ufunc_with_out,
    maybe_dispatch_ufunc_to_dunder_op,
)
from pandas.core.dtypes.generic import ABCDataFrame, ABCIndex, ABCSeries
from pandas.core.indexers import (
    getitem_returns_view,
)
from pandas.util._exceptions import find_stack_level

if TYPE_CHECKING:
    import astropy.units.typing as ut
    from pandas._typing import (
        DtypeObj,
        NumpySorter,
        NumpyValueArrayLike,
        NpDtype,
        npt,
    )
# In absence of a proper UnitBase class that also includes function units we define our own here
UnitInstance: TypeAlias = u.UnitBase | u.FunctionUnitBase


class InvalidUnitConversionError(ValueError):
    """
    The unit cannot be converted to another one.
    """


class InvalidUnitError(ValueError):
    """
    The unit does not exist.
    """


@deprecated("Use InvalidUnitConversionError instead.")
class InvalidUnitConversion(InvalidUnitConversionError):
    pass


@deprecated("Use InvalidUnitError instead.")
class InvalidUnit(InvalidUnitError):
    pass


@register_extension_dtype
class UnitsDtype(ExtensionDtype):
    """
    Description of the units type.

    The name is formed as "unit[.*]" where the inside of the square
    brackets must be a unit name as understood by astropy units.
    "unit" means the unit is not specified and will be extracted
    from the respective array.

    Parameters
    ----------
    unit : UnitInstance, optional
        The physical unit of this dtype

    TODO: reconsider the unspecified unit
    """

    BASE_NAME: str = "unit"

    type: type = u.Quantity
    kind: str = "O"

    _is_numeric: bool = False
    _metadata: tuple[str] = ("unit",)

    unit: UnitInstance | None

    def __init__(self, unit: UnitInstance | None = None) -> None:
        self.unit = unit

    @classmethod
    def construct_from_string(cls, string: str) -> UnitsDtype:
        if not isinstance(string, str):
            raise TypeError(
                f"'construct_from_string' expects a string, got {type(string)}"
            )
        if string == cls.BASE_NAME:
            return cls()
        match: re.Match[str] | None = re.match(
            f"{cls.BASE_NAME}\\[(?P<name>.*)\\]$", string
        )
        if not match:
            raise TypeError(f"Cannot construct a 'UnitsDtype' from '{string}'")
        unit_string = match["name"]
        with u.imperial.enable():
            return cls(u.Unit(unit_string))  # type: ignore[arg-type]

    def construct_array_type(self) -> type[ExtensionArray]:
        return UnitsExtensionArray

    @property
    def name(self) -> str:
        if self.unit is None:
            return self.BASE_NAME
        return f"{self.BASE_NAME}[{self.unit.to_string()}]"

    @property
    def na_value(self) -> u.Quantity:
        return u.Quantity(np.nan, self.unit)

    def __repr__(self) -> str:
        if self.unit is None:
            return f"{self.__class__.__name__}()"
        return f'{self.__class__.__name__}("{self.unit.to_string()}")'

    def _get_common_dtype(self, dtypes: list[DtypeObj]) -> DtypeObj | None:
        if len(set(dtypes)) == 1:
            # only itself
            return self

        def _get_physical_type(dtype: Any) -> PhysicalType | None:
            if isinstance(dtype, UnitsDtype):
                if dtype.unit:
                    return dtype.unit.physical_type
                return u.physical.dimensionless
            return None

        # Check that all types share the same physical type as self
        phy_type = _get_physical_type(self)
        if all(_get_physical_type(t) == phy_type for t in dtypes):
            return self

        # Different physical types, no common dtype
        return None

    @classmethod
    def _get_plot_converter(cls):
        from astropy.visualization import MplQuantityConverter

        return [(u.Quantity, MplQuantityConverter)]


def convert(
    q: u.Quantity,
    new_unit: ut.UnitLike,
    equivalencies: list[tuple[ut.UnitLike, ut.UnitLike, Callable]] | None = None,
) -> u.Quantity:
    """
    Convert quantity to a new unit.

    Customized to be a bit more universal than the original quantities by handling
    imperial units and temperature equivalencies.

    Parameters
    ----------
    q : Quantity
        The quantity to convert.
    new_unit : unit-like
        The unit to convert to.
    equivalencies : list of tuple, optional
        List of equivalencies to try if the conversion fails.
        See astropy documentation for details.

    Returns
    -------
    Quantity
        The converted quantity.

    Raises
    ------
    InvalidUnit
        When target unit does not exist.
    InvalidUnitConversion
        If the conversion is invalid.
    """
    with u.imperial.enable():
        try:
            return q.to(new_unit, equivalencies or [])
        except u.UnitConversionError:
            if q.unit.physical_type == "temperature":
                return q.to(new_unit, u.temperature())
            else:
                raise InvalidUnitConversionError(
                    f"Cannot convert unit '{q.unit}' to '{new_unit}'."
                ) from None
        except ValueError:
            raise InvalidUnitError(f"Unit '{new_unit}' does not exist.") from None


def as_quantity(
    obj: ut.QuantityLike | UnitsExtensionArray | ABCSeries, copy: bool = True
) -> u.Quantity:
    """
    Convert whatever input to a Quantity.

    Parameters
    ----------
    obj : QuantityLike or UnitsExtensionArray or Series
        The object to convert to a Quantity. This can be a QuantityLike, a UnitsExtensionArray,
        a timedelta64 array, or a list-like of strings, Series, that can be parsed as Quantities.
    copy : bool, default True
        Whether to copy the data if the input is already a Quantity or UnitsExtensionArray.
        This is ignored for list-like of strings, as they are already copied by list().

    Returns
    -------
    Quantity
        The input converted to a Quantity.
    """
    if isinstance(obj, u.Quantity):
        return u.Quantity(obj, copy=copy)
    elif isinstance(obj, UnitsExtensionArray):
        return u.Quantity(obj._value, obj._unit, copy=copy)
    elif isinstance(obj, ABCSeries) and isinstance(obj.dtype, UnitsDtype):
        return as_quantity(obj.array, copy=copy)  # type: ignore (We know it's a UnitsExtensionArray)
    elif is_array_like(obj) and obj.dtype == "timedelta64[ns]":  # type: ignore (We know it has a dtype)
        # Note: Timedelta is internally represented as int64
        return u.Quantity(np.asarray(obj, dtype=np.int64), "ns", copy=copy).to("s")
    elif is_list_like(obj):
        obj = list(obj)  # type: ignore (a list-like object can be converted to list)
        copy = False  # Already copied by list()
        if len(obj) == 0:
            return u.Quantity([], "")
        elif all(isinstance(item, str) for item in obj):
            with u.imperial.enable():
                return u.Quantity([u.Quantity(item) for item in obj])
    if copy and hasattr(obj, "copy"):
        obj = obj.copy()  # type: ignore
    return u.Quantity(obj)


class UnitsExtensionArray(ExtensionArray, ExtensionScalarOpsMixin):
    """
    Pandas extension array supporting physical quantities with units based on the astropy.units package.
    """

    # Adapted from MaskedArray to create new objects of UnitsExtensionArray for views and slices
    @classmethod
    def _simple_new(cls, values: np.ndarray, dtype: UnitsDtype) -> UnitsExtensionArray:
        """
        Create a new UnitsExtensionArray from the given values and dtype.

        Parameters
        ----------
        values : np.ndarray
            The numerical values (without unit).
        dtype : UnitsDtype
            The dtype of the new array, which contains the unit information.

        Returns
        -------
        UnitsExtensionArray
            A new UnitsExtensionArray with the given values and dtype.
        """
        result = UnitsExtensionArray.__new__(cls)
        result._dtype = dtype
        result._value = values
        return result

    def __init__(
        self, array, unit: ut.UnitLike | None = None, *, copy: bool = True
    ) -> None:
        q: u.Quantity = as_quantity(array, copy=copy)

        # Special handling for boolean arrays. Quantity does support boolean arrays,
        # treating `True` as `1` and `False` as `0`, but this is not sensible here
        # and can lead to rather unexpected behavior: `u.Quantity(True, u.m) == 1 * u.m` -> `True`.
        # The only expected path here is from pandas.Series.combine where boolean arrays appear
        # after comparison operations. The raised ValueError is caught there and handled properly.
        if isinstance(q.dtype, np.dtypes.BoolDType):
            raise ValueError(
                "Boolean array cannot sensible be converted to Quantity and therefore UnitsExtensionArray."
            )

        if isinstance(unit, str):
            with u.imperial.enable():
                unit: UnitInstance = u.Unit(unit)

        if q.unit.is_unity():
            if unit is not None:
                q = q * unit
        elif unit is not None and q.unit != unit:
            # Convert to target unit given by dtype as long as physical types match
            try:
                q = convert(q, unit)
            except InvalidUnitConversionError as e:
                raise InvalidUnitConversionError(
                    "Could not convert units in initialization of UnitsExtensionArray: "
                ) from e

        self._dtype: UnitsDtype = UnitsDtype(q.unit)
        self._value: np.ndarray[np.float64] = q.value.astype(float)

    @property
    def _unit(self) -> UnitInstance:
        """
        The physical unit of the array.
        """
        return self.dtype.unit

    @property
    def dtype(self) -> UnitsDtype:
        return self._dtype

    def __len__(self) -> int:
        return len(self._value)

    def __array__(
        self, dtype: NpDtype | None = None, copy: bool | None = None
    ) -> np.ndarray:
        """
        Convert implicitly to a numpy array.

        It will set writable flag to False if self is readonly and no copy is made.

        Parameters
        ----------
        dtype : dtype-like or None, default None
            The desired dtype for the array. If not given, will convert to object array containing Quantity objects.
            If given, will convert the numerical values to the given dtype and ignore the unit information.
        copy : bool, default None
            Whether to copy the data. If None, will always copy for object dtype, otherwise will defer to np.array's copy behavior.

        Returns
        -------
        np.ndarray
            The array representation of the data.
        """
        # Create array depending on dtype
        if dtype is None:
            dtype = object
        if dtype == object:  # noqa: E721 (the equality is complex here)
            if copy is False:
                raise ValueError(
                    "Cannot return object array without copy, as each element has to be its own Quantity object."
                )
            arr = np.array(list(as_quantity(self)), dtype=object)
            # Converting self first to a Quantity and then to a ndarray requires a copy, so copy flag will be set to True
            copy = True
        else:
            arr = np.asarray(self._value, dtype=dtype, copy=copy)

        # Set writable flag depending on self._readonly and only when no copy was made
        if self._readonly and copy is not True:
            arr.setflags(write=False)

        return arr

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any
    ):
        """
        Apply a numpy ufunc by delegating the unit handling to Quantity.

        UnitsExtensionArray inputs are converted to Quantities and the ufunc
        is applied to those, so that astropy handles the unit logic
        (e.g. np.sin of degrees). Quantity results are wrapped back into
        a UnitsExtensionArray.

        Parameters
        ----------
        ufunc : np.ufunc
            The ufunc being applied, e.g. np.sin.
        method : str
            How it is invoked: "__call__", "reduce", "accumulate", "at", ...
        *inputs : Any
            The operands, self among them.
        **kwargs : Any
            Extra ufunc options, e.g. `out`.

        Returns
        -------
        UnitsExtensionArray or Any
            Quantity array results wrapped as UnitsExtensionArray; scalars,
            booleans etc. returned as-is.
        """
        # Let pandas unbox Series/Index/DataFrame inputs and re-dispatch to us
        if any(isinstance(x, (ABCSeries, ABCIndex, ABCDataFrame)) for x in inputs):
            return NotImplemented

        # Keep operator-like ufuncs (np.add, np.greater, ...) flowing through
        # the dedicated dunder methods created by _create_arithmetic_method /
        # _create_comparison_method, as the inherited implementation did.
        result = maybe_dispatch_ufunc_to_dunder_op(
            self, ufunc, method, *inputs, **kwargs
        )
        if result is not NotImplemented:
            return result

        if "out" in kwargs:
            # Compute without `out`, then assign into the target
            # (same strategy as pandas' own extension arrays).
            return dispatch_ufunc_with_out(self, ufunc, method, *inputs, **kwargs)

        if method == "at" and getattr(inputs[0], "_readonly", False):
            # astropy cannot know about our read-only flag
            raise ValueError("Cannot modify read-only array")

        # No copy: `at` relies on the Quantity sharing memory with self
        converted = [
            as_quantity(x, copy=False) if isinstance(x, UnitsExtensionArray) else x
            for x in inputs
        ]
        result = getattr(ufunc, method)(*converted, **kwargs)

        def _wrap(res: Any) -> Any:
            if isinstance(res, u.Quantity) and res.ndim > 0:
                return type(self)(res)
            return res

        if isinstance(result, tuple):
            # Some ufuncs (divmod, modf, frexp) return multiple outputs
            return tuple(_wrap(item) for item in result)
        return _wrap(result)

    def __contains__(self, item: object) -> bool | np.bool_:
        """
        Return for `item in self`, supports NaN values and items of different, but convertible units.

        Parameters
        ----------
        item : object
            The item to check for membership. If not Quantity, will return False.

        Returns
        -------
        bool
            Whether the item is in the array.
        """
        # Check if item is a Quantity object, if not it cannot be in the UnitsExtensionArray
        if not isinstance(item, u.Quantity):
            return False

        # Check if item is na_value by checking if the item is scalar through the ndim parameter and nan
        if item.ndim == 0 and np.isnan(item):
            # Check that the physical type of the unit of the nan Quantity is the same as that of UnitsExtensionArray.
            # Here we are a bit flexible so `np.nan * u.cm` is considered to be the same as `np.nan * u.m` as the value
            # of the Quantity and therefore the scaling of the unit does not really matter for nan.
            if item.unit.physical_type == self._unit.physical_type:
                return np.isnan(self._value).any()
            return False
        return (item == self).any()  # type: ignore[union-attr]

    @property
    def nbytes(self) -> int:
        return self._value.nbytes + sys.getsizeof(self._unit)

    @classmethod
    def _from_sequence(cls, scalars, dtype=None, copy=False) -> UnitsExtensionArray:
        if dtype:
            result = cls(scalars, unit=dtype.unit, copy=copy)
        else:
            result = cls(scalars, copy=copy)
        return result

    @classmethod
    def _from_sequence_of_strings(
        cls, strings, *, dtype=None, copy=False
    ) -> UnitsExtensionArray:
        # Note: copy is ignored as we always convert the strings
        values: list[u.Quantity] = [u.Quantity(s) for s in strings]
        unit: UnitInstance = dtype.unit if dtype else None
        return UnitsExtensionArray(values, unit)

    @classmethod
    def _from_scalars(cls, scalars, *, dtype=None) -> UnitsExtensionArray:
        # Contrary to the superclass, this function will ignore the `dtype`
        # if given, and will always try to infer the `dtype` from the scalars.
        # This is due to arithmetic operation that are changing the unit and
        # thereby the `dtype`. The `dtype` giving to this function comes from
        # `self.dtype` in `_cast_pointwise_result`, but `self.dtype` is only the
        # original `dtype` of the left operand, not necessarily the correct
        # `dtype` of the result.
        try:
            result: UnitsExtensionArray = cls._from_sequence(scalars)
        except (ValueError, TypeError):
            raise
        except Exception:
            warnings.warn(
                "_from_scalars should only raise ValueError or TypeError. "
                "Consider overriding _from_scalars where appropriate.",
                stacklevel=find_stack_level(),
            )
            raise

        return result

    def to_quantity(self) -> u.Quantity:
        """
        Convert to native Quantity.

        Returns
        -------
        Quantity
            A new converted quantity.
        """
        return as_quantity(self)

    def unique(self) -> UnitsExtensionArray:
        return self.__class__(pd.unique(self._value), unit=self._unit)

    def searchsorted(
        self,
        value: NumpyValueArrayLike | u.Quantity | UnitsExtensionArray,
        side: Literal["left", "right"] = "left",
        sorter: NumpySorter | None = None,
    ) -> npt.NDArray[np.intp] | np.intp:
        # Convert self and the value to a Quantity
        self_q: u.Quantity = as_quantity(self)
        value_q: u.Quantity = as_quantity(value)

        # Use the u.Quantity.searchsorted function
        return self_q.searchsorted(value_q, side=side, sorter=sorter)

    def to(
        self,
        new_unit: ut.UnitLike,
        equivalencies: list[tuple[ut.UnitLike, ut.UnitLike, Callable]] | None = None,
    ) -> UnitsExtensionArray:
        """
        Convert to another unit (if possible).

        Parameters
        ----------
        new_unit : unit-like
            The unit to convert to.
        equivalencies : list of tuple, optional
            List of equivalencies to try if the conversion fails.

        Returns
        -------
        UnitsExtensionArray
            A new extension array with converted units
        """
        q: u.Quantity = self.to_quantity()
        new_data: u.Quantity = convert(q, new_unit, equivalencies)
        return UnitsExtensionArray(new_data)

    def astype(self, dtype, copy: bool = True):
        def _as_units_dtype(unit: UnitInstance) -> UnitsExtensionArray:
            return self.to(unit)

        if dtype == self.dtype:
            return self.copy() if copy else self
        elif isinstance(dtype, UnitsDtype):
            return _as_units_dtype(dtype.unit)
        elif dtype == "timedelta64[ns]":
            nanoseconds: u.Quantity = convert(as_quantity(self, copy=copy), "ns")
            return np.asarray(nanoseconds.value, dtype="timedelta64[ns]")
        elif isinstance(dtype, (str, pd.StringDtype)):
            str_values: list[str] = [str(q) for q in self.to_quantity()]
            return pd.Series(str_values, dtype=dtype).array
        elif dtype in ["O", "object", object]:
            return np.array([x * self._unit for x in self._value], dtype=object)
        elif isinstance(dtype, str):
            try:
                dtype = UnitsDtype(dtype)
                return _as_units_dtype(dtype.unit)
            except Exception:
                pass

        # Fall-back to default variant
        return ExtensionArray.astype(self, dtype, copy=copy)

    def view(self, dtype=None) -> UnitsExtensionArray:
        if dtype is not None:
            # TODO: Perhaps implement?
            raise NotImplementedError(dtype)
        result = UnitsExtensionArray.__new__(type(self))
        result._dtype = self.dtype
        result._value = self._value
        result._readonly = self._readonly
        return result

    def _formatter(self, boxed: bool = False):
        return lambda x: str(x) if isinstance(x, u.Quantity) else f"{x} {self._unit}"

    def __getitem__(self, item) -> u.Quantity | UnitsExtensionArray:
        # Return zerodim Quantity object for singular item
        if is_scalar(item):
            return u.Quantity(self._value[item], unit=self._unit)

        # Use pandas utility function to check and convert the item to a valid indexer
        item = check_array_indexer(self, item)

        # Create new UnitsExtensionArray
        result: UnitsExtensionArray = self._simple_new(self._value[item], self.dtype)

        # If the result is a view, keep read-only flag
        if getitem_returns_view(self, item):
            result._readonly = self._readonly

        return result

    def __setitem__(
        self, key, value: ut.QuantityLike | UnitsExtensionArray | None
    ) -> None:
        if self._readonly:
            raise ValueError("Cannot modify read-only array")

        # Convert None/NaN to Quantity with correct unit
        if value is None:
            value = np.nan
        if is_scalar(value) and np.isnan(value):
            value = u.Quantity(value, self._unit)

        # Use pandas utility function to check and convert the item to a valid indexer
        key = check_array_indexer(self, key)

        # Convert value to quantity and convert to same unit as self if necessary and possible
        q: u.Quantity = as_quantity(value)
        if q.isscalar or len(q) > 0:
            # Note: empty quantity is dimensionless and cannot be converted to this dim
            q = convert(q, self._unit)

        # Set the values at the given key to the numerical values of the quantity
        self._value[key] = q.value

    def take(
        self, indices, *, allow_fill=False, fill_value=None
    ) -> UnitsExtensionArray:
        if allow_fill:
            if fill_value is None or np.isnan(fill_value):
                fill_value = np.nan
            else:
                fill_value = fill_value.value
        values = take(
            self._value, indices, allow_fill=allow_fill, fill_value=fill_value
        )
        return UnitsExtensionArray._simple_new(values, self._dtype)

    @classmethod
    def _concat_same_type(cls, to_concat) -> UnitsExtensionArray:
        if len(to_concat) == 0:
            return UnitsExtensionArray([])
        elif len(to_concat) == 1:
            return to_concat[0]
        elif len(set(item._unit for item in to_concat)) != 1:
            # This actually never happens but left here for completeness.
            raise ValueError("Not all concatenated arrays have the same units.")
        else:
            return UnitsExtensionArray(
                np.concatenate([item._value for item in to_concat]), to_concat[0]._unit
            )

    def isna(self):
        return np.isnan(self._value)

    def interpolate(
        self,
        *,
        method: str,
        axis: int,
        index,
        limit,
        limit_direction,
        limit_area,
        copy: bool,
        **kwargs,
    ):
        arr = pd.array(self, dtype=float)
        interpolated = arr.interpolate(
            method=method,
            axis=axis,
            index=index,
            limit=limit,
            limit_direction=limit_direction,
            limit_area=limit_area,
            copy=copy,
            **kwargs,
        )
        return self._simple_new(interpolated, self.dtype)

    @classmethod
    def _create_arithmetic_method(cls, op):
        op_name = f"__{op.__name__}__"
        is_multiplication: bool = op_name in [
            "__mul__",
            "__rmul__",
            "__truediv__",
            "__rtruediv__",
        ]
        is_divmod = op_name in ["__divmod__", "__rdivmod__"]

        def _binop(self, other):
            if isinstance(other, (ABCIndex, ABCSeries, ABCDataFrame)):
                # rely on pandas to unbox and dispatch to us
                return NotImplemented

            # For multiplication and division other can also be a unit
            if is_multiplication and isinstance(other, UnitInstance):
                other = u.Quantity(1, other)

            self_q = as_quantity(self)
            other_q = as_quantity(other)
            result_q = op(self_q, other_q)

            if is_divmod:
                # divmod returns a tuple of results
                return cls(result_q[0]), cls(result_q[1])
            return cls(result_q)

        return set_function_name(_binop, op_name, cls)

    @classmethod
    def _create_comparison_method(cls, op):
        op_name = f"__{op.__name__}__"

        def _binop(self, other):
            if isinstance(other, (ABCIndex, ABCSeries, ABCDataFrame)):
                # rely on pandas to unbox and dispatch to us
                return NotImplemented

            # Convert the thing to quantities
            self_q = as_quantity(self)

            if op_name in ["__eq__", "__ne__"]:
                try:
                    other_q = as_quantity(other)
                    if other_q.unit != self_q.unit:
                        # This enables comparison of temperature values
                        other_q = convert(other_q, self_q.unit)
                    return op(self_q, other_q)
                except (TypeError, InvalidUnitConversionError):
                    # Compare things that cannot be converted to quantity, using astropy logic
                    return op(self_q, other)

            other_q = as_quantity(other)
            if other_q.unit != self_q.unit:
                # This enables comparison of temperature values
                other_q = convert(other_q, self_q.unit)
            return op(self_q, other_q)

        return set_function_name(_binop, op_name, cls)

    def __neg__(self):
        return UnitsExtensionArray._simple_new(-self._value, self.dtype)

    def __pos__(self) -> UnitsExtensionArray:
        return self.copy()

    def __abs__(self):
        return UnitsExtensionArray._simple_new(np.abs(self._value), self.dtype)

    def copy(self) -> UnitsExtensionArray:
        return UnitsExtensionArray._simple_new(self._value.copy(), self.dtype)

    def _reduce(
        self, name: str, skipna: bool = True, keepdims: bool = False, **kwargs
    ) -> UnitsExtensionArray | u.Quantity:
        # Borrowed from IntegerArray

        # Implemented by astropy:
        if name in ("min", "max", "sum", "mean", "std", "var"):
            q: u.Quantity = self.to_quantity()
            if name in ["std", "var"]:
                kwargs = {"ddof": kwargs.pop("ddof", 1)}
            else:
                kwargs = {}
            if skipna:
                q = q[~np.isnan(q)]
            result: u.Quantity = getattr(q, name)(**kwargs)

        # Not implemented by astropy: Recycle methods from pandas to manage nans and manage the units correctly:
        elif name in ("median", "sem", "skew", "kurt"):
            data = self._value
            method = getattr(
                nanops, "nan" + name
            )  # use pd.nanops.nanskew, pd.nanops.nankurt, etc
            result_without_dim = method(data, skipna=skipna)
            if name in ("skew", "kurt"):
                result = u.Quantity(result_without_dim, u.dimensionless_unscaled)
            else:
                result = u.Quantity(result_without_dim, self._unit)

        elif name in ("any", "all", "prod"):
            raise TypeError(f"Cannot perform '{name}' with type '{self.dtype}'")

        else:
            raise ValueError(f"Invalid reduce operation: '{name}'")

        if keepdims:
            return self._from_scalars([result], dtype=self.dtype)
        return result

    def _accumulate(self, name: str, skipna: bool = True, **kwargs):
        q: u.Quantity = self.to_quantity()
        if name == "cumprod" and (self._unit is not u.dimensionless_unscaled):
            raise TypeError(
                "Cannot use 'accumulate' method on ufunc multiply with a UnitsExtensionArray of unit "
                "{self._unit} instance as it would change the unit."
            )

        q: u.Quantity = self.to_quantity()

        if name == "cummin":
            result_q = np.minimum.accumulate(q, **kwargs)

        elif name == "cummax":
            result_q = np.maximum.accumulate(q, **kwargs)
        else:
            result_q = getattr(q, name)(**kwargs)

        return self.__class__(result_q)

    def _values_for_factorize(self) -> tuple[np.ndarray, Any]:
        return self._value, None

    def _values_for_argsort(self) -> np.ndarray:
        return self._value

    @classmethod
    def _from_factorized(cls, values, original) -> UnitsExtensionArray:
        return UnitsExtensionArray(values, original.dtype.unit)

    def _values_for_json(self) -> np.ndarray:
        result = self._value.astype(str) + f" {self._unit}"
        return result

    def value_counts(self, dropna=True) -> pd.Series:
        # Units preserved in the result index
        result = pd.Index(self._value).value_counts(dropna=dropna, sort=False)
        result_index = UnitsExtensionArray(result.index, self.dtype.unit)
        result.index = result_index
        return result


UnitsExtensionArray._add_arithmetic_ops()
UnitsExtensionArray._add_comparison_ops()
UnitsExtensionArray.__pow__ = UnitsExtensionArray._create_arithmetic_method(
    operator.pow
)


@register_series_accessor("units")
class UnitsSeriesAccessor:
    """
    Accessor adding unit functionality to series.

    Parameters
    ----------
    series : Series[UnitsExtensionArray]
        The series the accessor methods are applied on.
    """

    series: pd.Series[UnitsExtensionArray]

    def __init__(self, series: pd.Series[UnitsExtensionArray]) -> None:
        if not isinstance(series.array, UnitsExtensionArray):
            raise AttributeError("Only UnitsExtensionArray has units accessor.")
        self.series = series

    @property
    def unit(self) -> UnitInstance:
        """
        The Series' unit.

        Returns
        -------
        UnitInstance
        """
        return self._array._unit

    @property
    def _array(self) -> UnitsExtensionArray:
        """
        Shortcut to the extension array of the series.
        """
        return self.series.array  # type: ignore

    def _wrap(self, result: UnitsExtensionArray) -> pd.Series:
        """
        Construct a series with different data but the same index and name.
        """
        return pd.Series(result, name=self.series.name, index=self.series.index)

    def to(
        self,
        unit: ut.UnitLike,
        equivalencies: list[tuple[ut.UnitLike, ut.UnitLike, Callable]] | None = None,
    ) -> pd.Series:
        """
        Convert series to another unit.

        Parameters
        ----------
        unit : unit-like
            The unit to convert to.
        equivalencies : list of tuple, optional
            List of equivalencies to try if the conversion fails. See astropy documentation for details.

        Returns
        -------
        Series
            A new converted series.
        """
        new_array: UnitsExtensionArray = self._array.to(unit, equivalencies)
        return self._wrap(new_array)

    def to_quantity(self) -> u.Quantity:
        """
        Convert series to native Quantity.

        Returns
        -------
        Quantity
            A new converted quantity.
        """
        return self._array.to_quantity()

    def to_si(self) -> pd.Series:
        """
        Convert series to a relevant SI unit.

        Returns
        -------
        Series
            A new converted series.
        """
        q: u.Quantity = self.to_quantity()
        new_array: UnitsExtensionArray = UnitsExtensionArray(q.si)
        return self._wrap(new_array)


# TODO: Add more useful methods for multi-column conversion?
@register_dataframe_accessor("units")
class UnitsDataFrameAccessor:
    """
    Accessor adding unit functionality to data frames.

    Parameters
    ----------
    df : DataFrame
        The dataframe the accessor methods are applied on.
    """

    df: pd.DataFrame

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df

    def to_si(self) -> pd.DataFrame:
        """
        Convert all columns that are of unit type to SI.

        Returns
        -------
        DataFrame
            A new converted DataFrame.
        """

        def _f(col):
            try:
                return col.units.to_si()
            except AttributeError:
                return col

        return self.df.apply(_f)
