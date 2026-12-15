# ruff: disable[F401,F811]
from __future__ import annotations

import operator

import astropy.units as u
import astropy.units.quantity_helper as qh
import numpy as np
import numpy._core.umath as np_umath
import pandas as pd
import pandas.testing as tm
import pytest
from io import StringIO
from packaging.version import Version
from pandas.core import ops, roperator
from pandas.tests.extension import base
from pandas.tests.extension.base import BaseOpsUtil
from pandas.tests.extension.base.base import BaseExtensionTests

# The PlottingTests class was added in pandas 3.1.0, so we need to handle the case
# where it is not available in earlier versions.
try:
    from pandas.tests.extension.base import BasePlottingTests
except ImportError:
    BasePlottingTests = object  # type: ignore[assignment]

from pandas.tests.extension.conftest import (
    as_array,
    as_frame,
    as_series,
    fillna_method,
    groupby_apply_op,
    invalid_scalar,
    use_numpy,
)

from pandas_units_extension import (
    InvalidUnitConversionError,
    UnitsDtype,
    UnitsExtensionArray,
    UnitsSeriesAccessor,
    as_quantity,
)

skip_pandas_lt_3_1: pytest.MarkDecorator = pytest.mark.skipif(
    Version(pd.__version__).release < (3, 1, 0),
    reason="Only implemented for pandas >= 3.1.0",
)

_all_arithmetic_operators: list[str] = [
    "__add__",
    "__radd__",
    "__sub__",
    "__rsub__",
    "__mul__",
    "__rmul__",
    "__floordiv__",
    "__rfloordiv__",
    "__truediv__",
    "__rtruediv__",
    # '__pow__',
    # '__rpow__',
    "__mod__",
    "__rmod__",
]
_all_equality_comparison_operators = [operator.eq, operator.ne]
_all_ordering_comparison_operators = [
    operator.le,
    operator.lt,
    operator.ge,
    operator.gt,
]


@pytest.fixture(
    params=_all_equality_comparison_operators + _all_ordering_comparison_operators
)
def comparison_op(request):
    return request.param


@pytest.fixture(params=_all_equality_comparison_operators)
def equality_comparison_op(request):
    return request.param


@pytest.fixture(params=_all_ordering_comparison_operators)
def ordering_comparison_op(request):
    return request.param


@pytest.fixture(params=_all_arithmetic_operators)
def all_arithmetic_operators(request):
    return request.param


@pytest.fixture(params=[True, False])
def using_nan_is_na(request):
    opt = request.param
    with pd.option_context("future.distinguish_nan_and_na", not opt):
        yield opt


@pytest.fixture
def data():
    return UnitsExtensionArray([1, 2] + 8 * [3], u.m)


@pytest.fixture()
def data_for_twos():
    return UnitsExtensionArray([2] * 10, u.m)


@pytest.fixture
def data_missing():
    """
    Length-2 array with [NA, Valid].
    """
    return UnitsExtensionArray([np.nan, 1] * u.m)


@pytest.fixture
def simple_data():
    return UnitsExtensionArray([1, 2, 3], u.m)


@pytest.fixture
def incoercible_data():
    return [u.Quantity(1, "kg"), u.Quantity(1, "m")]


@pytest.fixture
def coercible_data():
    return [u.Quantity(1, "kg"), u.Quantity(1, "g")]


@pytest.fixture(params=["data", "data_missing"])
def all_data(request, data, data_missing):
    """
    Parametrized fixture giving 'data' and 'data_missing'.
    """
    if request.param == "data":
        return data
    elif request.param == "data_missing":
        return data_missing


@pytest.fixture
def dtype():
    return UnitsDtype(u.m)


@pytest.fixture
def na_cmp():
    # Note: np.nan != np.nan
    def cmp(x: u.Quantity, y: u.Quantity) -> bool:
        if np.isnan(x.value):
            return np.isnan(y.value)
        else:
            return x == y

    return cmp


@pytest.fixture
def na_value():
    # Must be the same unit as others
    return np.nan * u.m


@pytest.fixture
def data_for_grouping():
    return UnitsExtensionArray([2, 2, np.nan, np.nan, 1, 1, 2, 3], u.g)


@pytest.fixture
def data_for_sorting():
    """
    Length-3 array with a known sort order.

    This should be three items [B, C, A] with
    A < B < C
    """
    return UnitsExtensionArray([2, 3, 1], u.m)


@pytest.fixture
def data_missing_for_sorting():
    """
    Length-3 array with a known sort order.

    This should be three items [B, NA, A] with
    A < B and NA missing.
    """
    return UnitsExtensionArray([3, np.nan, 1], u.m)


@pytest.fixture
def data_repeated(data):
    def gen(count):
        for _ in range(count):
            yield data

    return gen


_all_numeric_reductions = [
    "count",
    "sum",
    "max",
    "min",
    "mean",
    "prod",
    "std",
    "var",
    "median",
    "kurt",
    "skew",
    "sem",
]


@pytest.fixture
def sort_by_key():
    return None


@pytest.fixture(params=_all_numeric_reductions)
def all_numeric_reductions(request):
    return request.param


# These are not implemented
_all_boolean_reductions = ["all", "any"]


@pytest.fixture(params=["cumsum", "cumprod", "cummin", "cummax"])
def all_numeric_accumulations(request):
    return request.param


@pytest.fixture(params=_all_boolean_reductions)
def all_boolean_reductions(request):
    return request.param


_all_reductions = _all_numeric_reductions + _all_boolean_reductions


@pytest.fixture(params=_all_reductions)
def all_reductions(request):
    """
    Fixture for all (boolean + numeric) reduction names.
    """
    return request.param


@pytest.fixture(params=[True, False])
def box_in_series(request):
    """Whether to box the data in a Series"""
    return request.param


class TestAccumulateTests(base.BaseAccumulateTests):
    def _supports_accumulation(self, ser: pd.Series, op_name: str) -> bool:

        if op_name == "cumprod" and (ser.dtype.unit is not u.dimensionless_unscaled):
            return False
        # Do we expect this accumulation to be supported for this dtype?
        # We default to assuming "no"; subclass authors should override here.
        return True

    def check_accumulate(self, ser: pd.Series, op_name: str, skipna: bool):
        try:
            alt = ser.astype("float64")
        except (TypeError, ValueError):
            # e.g. Period can't be cast to float64 (TypeError)
            #      String can't be cast to float64 (ValueError)
            alt = ser.astype(object)

        result = getattr(ser, op_name)(skipna=skipna).astype("float64")
        expected = getattr(alt, op_name)(skipna=skipna)
        tm.assert_series_equal(result, expected, check_dtype=False)

    @pytest.mark.parametrize("skipna", [True, False])
    def test_cumprod_dimensionless_unit(self, skipna):
        data = UnitsExtensionArray([1, 2, 3], u.dimensionless_unscaled)
        self.test_accumulate_series(data, "cumprod", skipna)


class TestConstructors(base.BaseConstructorsTests):
    pass


class TestCasting(base.BaseCastingTests):
    def test_compatible_conversion(self):
        s = pd.Series([3, 4], dtype="unit[m]")
        result = s.astype("unit[cm]")
        expected = pd.Series([300, 400], dtype="unit[cm]")
        tm.assert_series_equal(result, expected)

    @pytest.mark.parametrize("generic", [False, True])
    def test_convert_from_object(self, generic):
        s = pd.Series([2, 3] * u.m)
        dtype = "unit" if generic else "unit[m]"
        result = s.astype(dtype)
        expected = pd.Series([2, 3], dtype="unit[m]")
        tm.assert_series_equal(result, expected)

    def test_convert_from_timedelta(self):
        s = pd.Series(pd.timedelta_range(0, periods=3, freq="h"))
        result = s.astype("unit")
        expected = pd.Series([0, 3600, 7200], dtype="unit[s]")
        tm.assert_series_equal(result, expected)

    def test_astype_timedelta(self):
        s = pd.Series([0, 1, 2], dtype="unit[h]")
        result = s.astype("timedelta64[ns]")
        expected = pd.Series(pd.timedelta_range(0, periods=3, freq="h"))
        tm.assert_series_equal(result, expected)


class TestDtype(base.BaseDtypeTests):
    @pytest.mark.parametrize(("f", "expected"), [(str, "unit"), (repr, "UnitsDtype()")])
    def test_str_and_repr_without_unit(self, f, expected):
        dtype = UnitsDtype()
        assert f(dtype) == expected


class TestGroupBy(base.BaseGroupbyTests):
    @pytest.mark.xfail(
        Version(pd.__version__).release < (3, 1, 0),
        reason="Test fails on pandas below 3.1.0, see pandas GH #64111",
    )
    def test_groupby_agg_extension(self, data_for_grouping):
        return super().test_groupby_agg_extension(data_for_grouping)

    @pytest.mark.xfail(
        reason="The UnitsDtype is non of the dtypes for which the test expects a successful grouping, therefore no TypeError is raised",
    )
    def test_in_numeric_groupby(self, data_for_grouping):
        return super().test_in_numeric_groupby(data_for_grouping)


class TestGetitem(base.BaseGetitemTests):
    def test_unitless(self):
        series = pd.Series([0, 1, 2], dtype="unit[]")
        new_index = [2, 4]
        result = series.reindex(new_index)
        expected = pd.Series([2, np.nan], dtype="unit[]", index=new_index)
        tm.assert_series_equal(result, expected)


class TestInterface(base.BaseInterfaceTests):
    def test_contains_unit_aware_na_values(self, data_missing):
        """Test that various na-values are or are not in data_missing"""
        # data_missing is of dtype unit[m] so `np.nan * u.m` should be in it
        assert (np.nan * u.m) in data_missing

        # UnitsExtensionArray is flexible in regards to the unit of a na-value
        # for __contains__() as long as the physical type is the same (here length),
        # so `np.nan * u.cm` should also be in data_missing
        assert (np.nan * u.cm) in data_missing

        # However a different physical type like time for `np.nan * u.s` should not be
        assert (np.nan * u.s) not in data_missing


class TestMethods(base.BaseMethodsTests):
    xfail_pandas_3_1_where: pytest.MarkDecorator = pytest.mark.xfail(
        Version(pd.__version__).release >= (3, 1, 0),
        reason="Test fails on pandas above 3.1.0, see pandas GH #67925 as list of Quantities (other object of where) is tried to be converted to a floats",
    )

    @xfail_pandas_3_1_where
    @skip_pandas_lt_3_1
    def test_where_series_listlike_other(self, data):
        super().test_where_series_listlike_other(data)

    @xfail_pandas_3_1_where
    @skip_pandas_lt_3_1
    def test_where_series_listlike_other_wrong_length(self, data):
        super().test_where_series_listlike_other_wrong_length(data)

    @xfail_pandas_3_1_where
    @skip_pandas_lt_3_1
    def test_mask_listlike_other_inplace(self, data):
        super().test_mask_listlike_other_inplace(data)

    def test_searchsorted_unit_aware(self, as_series):
        arr: UnitsExtensionArray = UnitsExtensionArray([1, 2, 3], u.m)

        if as_series:
            arr = pd.Series(arr)

        # Check that simple 1 m equivalent is same position as first element,
        # therefore 0 for left and 1 for right side
        a = u.Quantity(1, "m")
        assert arr.searchsorted(a) == 0
        assert arr.searchsorted(a, side="right") == 1

        # Check that 200 cm is equivalent to 2 m in searchsorted
        b = u.Quantity(200, "cm")
        assert arr.searchsorted(b) == 1
        assert arr.searchsorted(b, side="right") == 2

        # Check that 0.003 km is equivalent to 3 m in searchsorted
        c = u.Quantity(0.003, "km")
        assert arr.searchsorted(c) == 2
        assert arr.searchsorted(c, side="right") == 3

    @pytest.mark.parametrize(
        ("dropna", "expected_index", "expected_values"),
        [
            pytest.param(True, [1, 2], [2, 1], id="dropna=True"),
            pytest.param(False, [1, 2, np.nan], [2, 1, 1], id="dropna=False"),
        ],
    )
    def test_value_counts(self, dropna, expected_index, expected_values):
        # Custom test required, as the parent removes the units info
        s = pd.Series([1, 1, 2, np.nan], dtype="unit[m]")
        result = s.value_counts(dropna=dropna)
        expected = pd.Series(
            expected_values,
            index=UnitsExtensionArray(expected_index, unit=u.m),
            dtype="int64",
            name="count",
        )
        tm.assert_series_equal(result, expected)

    def test_interpolate(self):
        # Verify that interpolation fills  missing values and retaining the unit dtype
        arr = UnitsExtensionArray([1.0, np.nan, 3.0], u.m)
        result = arr.interpolate(
            method="linear",
            axis=0,
            index=pd.Index([0, 1, 2]),
            limit=None,
            limit_direction="forward",
            limit_area=None,
            copy=True,
        )
        expected = UnitsExtensionArray([1.0, 2.0, 3.0], u.m)
        tm.assert_extension_array_equal(result, expected)


class TestReshaping(base.BaseReshapingTests):
    pass


class TestReduce(base.BaseReduceTests):
    def _supports_reduction(self, ser: pd.Series, op_name: str) -> bool:
        # List all supported numeric reductions
        return op_name in {
            "count",
            "sum",
            "max",
            "min",
            "mean",
            "std",
            "var",
            "median",
            "sem",
            "skew",
            "kurt",
        }

    def _get_expected_reduction_dtype(self, arr, op_name: str, skipna: bool):
        # Besides `var`, `skew`, and `kurt` all reductions retain the same unit so same dtype.
        # `var` returns a squared unit and the new expected dtype is calculated and returned
        if op_name in {"var"}:
            return UnitsDtype(arr._unit**2)

        # `skew` and `kurt` are dimensionless
        if op_name in {"skew", "kurt"}:
            return UnitsDtype(u.dimensionless_unscaled)
        return arr.dtype

    def check_reduce(self, ser: pd.Series, op_name: str, skipna: bool):
        # We must check float values
        res_op = getattr(ser, op_name)
        exp_op = getattr(ser.astype("float64"), op_name)
        # count does not support skipna
        if op_name == "count":
            result = res_op()
            expected = exp_op()
        else:
            # We convert the result to float64 to compare float values
            result: np.float64 = res_op(skipna=skipna).value
            expected: np.float64 = exp_op(skipna=skipna)
        np.testing.assert_almost_equal(result, expected)

    # We include some trusted results on top of pandas' ones
    def test_sum(self, data, data_missing):
        assert pd.Series(data).sum() == 27 * u.m
        assert np.isnan(pd.Series(data_missing).sum(skipna=False))
        assert pd.Series(data_missing).sum() == 1 * u.m

    def test_mean(self, data):
        assert np.allclose(pd.Series(data).mean() / u.m, 2.7)

    def test_min(self, data):
        assert pd.Series(data).min() == 1 * u.m

    def test_max(self, data):
        assert pd.Series(data).max() == 3 * u.m

    def test_median(self, data):
        assert pd.Series(data).median() == 3 * u.m

    def test_std(self, data):
        assert np.allclose(pd.Series(data).std() / u.m, 0.6749486)

    def test_sem(self, data):
        assert np.allclose(pd.Series(data).sem() / u.m, 0.21343747458109494)

    def test_var(self, data):
        assert np.allclose(pd.Series(data).var() / (u.m**2), 0.4555555555555555)

    def test_skew(self, data):
        assert np.allclose(pd.Series(data).skew(), -2.276596265448445)

    def test_kurt(self, data):
        assert np.allclose(pd.Series(data).kurt(), 4.765020820939921)

    @pytest.mark.parametrize("method", ["any", "all", "prod"])
    def test_unsupported(self, data, method):
        with pytest.raises(TypeError):
            getattr(pd.Series(data), method)()

    @skip_pandas_lt_3_1
    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    @pytest.mark.parametrize("skipna", [True, False])
    def test_reduce_array(self, request, data, all_reductions, skipna: bool):
        # UnitsExtensionArray does implement dedicated reduction methods yet, therefore
        # is expected to fail for reductions where _supports_reduction returns True
        if all_reductions == "count":
            pytest.xfail(
                "Reduction count is not supported by UnitsExtensionArray._reduce"
            )
        super().test_reduce_array(request, data, all_reductions, skipna)


class TestSetitem(base.BaseSetitemTests):
    @pytest.mark.xfail(
        reason="The `to_numpy` function used in this test wrongfully assumes a view and therefore sets the writable flag to false."
    )
    def test_readonly_propagates_to_numpy_array_method(self, data):
        super().test_readonly_propagates_to_numpy_array_method(data)

    @pytest.mark.xfail(
        Version(pd.__version__).release < (3, 2, 0),
        reason="Index.get_loc() returns a InvalidIndexError instead of the expected KeyError (key not in index for setter) because Quantity is an instance of abc.Iterable",
    )
    def test_loc_setitem_with_expansion_preserves_ea_index_dtype(self, data):
        super().test_loc_setitem_with_expansion_preserves_ea_index_dtype(data)


class TestParsing(base.BaseParsingTests):
    @pytest.mark.parametrize("generic", [False, True])
    def test_series_from_string_list(self, generic):
        source = ["1 m", "2 m"]
        dtype = "unit" if generic else "unit[m]"
        result = pd.Series(source, dtype=dtype)
        expected = pd.Series([1, 2], dtype="unit[m]")
        tm.assert_series_equal(result, expected)


class TestMissing(base.BaseMissingTests):
    pass


class TestPrinting(base.BasePrintingTests):
    pass


class TestQuantile:
    # Regression test for issue #1
    def test_returns_correct_unit(self):
        source = pd.Series([1, 2, 3], dtype="unit[m]")
        result = source.quantile(0.5)
        assert result == 2.0 * u.m


class TestArithmeticsOps(base.BaseArithmeticOpsTests):
    divmod_exc = None
    series_scalar_exc = None
    frame_scalar_exc = None
    series_array_exc = None

    @pytest.mark.xfail(
        Version(pd.__version__).release >= (3, 1, 0),
        reason="Test fails on pandas above 3.1.0, see pandas GH #67291 as UnitsExtensionArray not compatible with zerodim object array",
    )
    def test_arith_series_with_array(self, data, all_arithmetic_operators):
        super().test_arith_series_with_array(data, all_arithmetic_operators)

    def test_arith_series_with_scalar_pow(self, data):
        s = pd.Series(data)
        result = s**2
        expected = pd.Series([1, 4] + 8 * [9], dtype="unit[m^2]")
        tm.assert_series_equal(result, expected)

        result2 = s ** (-2)
        expected2 = pd.Series([1, 1 / 4] + 8 * [1 / 9], dtype="unit[m^(-2)]")
        tm.assert_series_equal(result2, expected2)

    def test_add_incompatible_units(self):
        s1 = pd.Series([1, 2, 3, 4], dtype="unit[kg]")
        s2 = pd.Series([3, 4, 3, 4], dtype="unit[m]")
        with pytest.raises(u.UnitConversionError):
            s1 + s2

    def test_add_compatible_units(self):
        s1 = pd.Series([1, 2, 3, 4], dtype="unit[m]")
        s2 = pd.Series([3, 4, 3, 4], dtype="unit[km]")

        expected = pd.Series([3001, 4002, 3003, 4004], dtype="unit[m]")
        result = s1 + s2
        tm.assert_series_equal(expected, result)

    def test_divmod(self, data):
        """Overwritten from base class to compare with Quantity object instead of dimensionless 0"""
        ser = pd.Series(data)
        self._check_divmod_op(ser, divmod, ser[0])
        self._check_divmod_op(ser[0], ops.rdivmod, ser)

    @pytest.mark.parametrize(
        ("op", "expected_dtype"),
        [
            (operator.mul, "unit[m^2]"),
            (roperator.rmul, "unit[m^2]"),
            (operator.truediv, "unit[]"),
            (roperator.rtruediv, "unit[]"),
        ],
    )
    def test_mul_div_with_unit(self, data, op, expected_dtype):
        s = pd.Series(data)
        result: pd.Series = op(s, u.m)
        expected = pd.Series(op(data.to_quantity(), u.m), dtype=expected_dtype)
        tm.assert_series_equal(result, expected)


compare_scalar_mark_xfail: pytest.MarkDecorator = pytest.mark.xfail(
    Version(pd.__version__).release < (3, 1, 0),
    reason="Test fails on pandas below 3.1.0, see pandas GH #64365",
)


class TestComparisonOps(base.BaseComparisonOpsTests):
    @pytest.mark.parametrize(
        "op",
        [
            *_all_equality_comparison_operators,
            *[
                pytest.param(op, marks=compare_scalar_mark_xfail)
                for op in _all_ordering_comparison_operators
            ],
        ],
    )
    def test_compare_scalar(self, data, op):
        return super().test_compare_scalar(data, op)

    def test_comparable_units(self):
        s1 = pd.Series([1000, 2000, 3000], dtype="unit[m]")
        s2 = pd.Series([1, 2, 3], dtype="unit[km]")
        s3 = pd.Series([1, 3, 0], dtype="unit[km]")

        assert all(s1 == s2)

        result = s1 < s3
        expected = pd.Series([False, True, False])
        tm.assert_series_equal(expected, result)

    @pytest.mark.parametrize(
        "other",
        [
            pytest.param(pd.Series([270, 270, 270], dtype="unit[K]"), id="series"),
            pytest.param(270 * u.K, id="value"),
        ],
    )
    def test_temperature_inequality(self, other):
        s = pd.Series([0, -10, 10], dtype="unit[deg_C]")

        result = s < other
        expected = pd.Series([False, True, False])
        tm.assert_series_equal(expected, result)

    @pytest.mark.parametrize(
        "other",
        [
            pytest.param(pd.Series([273.15, 274, 0], dtype="unit[K]"), id="series"),
            pytest.param(32 * u.imperial.deg_F, id="value"),
        ],
    )
    def test_temperature_equality(self, other):
        s = pd.Series([0, -10, 10], dtype="unit[deg_C]")
        result = s == other
        expected = pd.Series([True, False, False])
        tm.assert_series_equal(expected, result)

    def test_incomparable_units(self, ordering_comparison_op):
        s1 = pd.Series([1000, 2000, 3000], dtype="unit[m]")
        s2 = pd.Series([1000, 2000, 3000], dtype="unit[s]")

        with pytest.raises(InvalidUnitConversionError):
            ordering_comparison_op(s1, s2)

    @pytest.mark.parametrize(
        "other",
        [
            pytest.param(1, id="number"),
            pytest.param(pd.Series([1, 2, 3]), id="series"),
        ],
    )
    def test_with_incompatible_non_units(self, ordering_comparison_op, other):
        s = pd.Series([1000, 2000, 3000], dtype="unit[m]")
        with pytest.raises(InvalidUnitConversionError):
            ordering_comparison_op(s, other)
        with pytest.raises(InvalidUnitConversionError):
            ordering_comparison_op(other, s)

    @pytest.mark.parametrize(
        ("other", "expected_equal"),
        [
            pytest.param(1, pd.Series([False, False]), id="number"),
            pytest.param("1 m", pd.Series([True, False]), id="string-as-unit"),
            pytest.param("m", pd.Series([False, False]), id="string"),
            pytest.param(1 * u.m, pd.Series([True, False]), id="quantity"),
            pytest.param(pd.Series([1, 2]), pd.Series([False, False]), id="series"),
            pytest.param(
                pd.Series([100, 50], dtype="unit[cm]"),
                pd.Series([True, False]),
                id="series-with-compatible-unit",
            ),
            pytest.param(
                pd.Series([1, 2], dtype="unit[kg]"),
                pd.Series([False, False]),
                id="series-with-incompatible-unit",
            ),
        ],
    )
    def test_eq_ne(self, other, expected_equal, equality_comparison_op):
        s = pd.Series([1, 2], dtype="unit[m]")
        if equality_comparison_op == operator.eq:
            expected = expected_equal
        else:
            expected = ~expected_equal
        result = equality_comparison_op(s, other)
        tm.assert_series_equal(result, expected)


class TestRepr:
    def test_repr(self, simple_data):
        expected: str = (
            "<UnitsExtensionArray>\n[1.0 m, 2.0 m, 3.0 m]\nLength: 3, dtype: unit[m]"
        )
        assert expected == repr(simple_data)

    def test_series_repr(self, simple_data):
        expected: str = "0    1.0 m\n1    2.0 m\n2    3.0 m\ndtype: unit[m]"
        assert expected == repr(pd.Series(simple_data))


class TestUnaryOpsTests(base.BaseUnaryOpsTests):
    pass


@pytest.mark.skipif(
    Version(pd.__version__) < Version("3.1.0"),
    reason="Plotting support for EA was added in pandas 3.1.0, see pandas GH #64535",
)
class TestPlottingTests(BasePlottingTests):
    def test_plot_compatible_units(self):
        pytest.importorskip("matplotlib")
        s1 = pd.Series([1, 2, 3], dtype="unit[m]")
        s2 = pd.Series([50, 150, 250], dtype="unit[cm]")
        df = pd.DataFrame({"s1": s1, "s2": s2})
        df.plot()

    def test_plot_incompatible_units(self):
        mpl = pytest.importorskip("matplotlib")
        s1 = pd.Series([1, 2, 3], dtype="unit[m]")
        s2 = pd.Series([50, 150, 250], dtype="unit[s]")
        df = pd.DataFrame({"s1": s1, "s2": s2})
        with pytest.raises(mpl.units.ConversionError):
            df.plot()


class TestUnitsSeriesAccessor(BaseOpsUtil):
    def test_init(self, simple_data):
        s = pd.Series(simple_data)
        assert isinstance(s.units, UnitsSeriesAccessor)

    def test_invalid_type(self):
        s = pd.Series([1, 2, 3])
        with pytest.raises(AttributeError):
            _ = s.units

    def test_to(self, simple_data):
        s = pd.Series(simple_data)
        result = s.units.to("mm")
        expected = pd.Series([1000, 2000, 3000], dtype="unit[mm]")
        tm.assert_series_equal(result, expected)

    def test_to_quantity(self, simple_data):
        s = pd.Series(simple_data)
        result = s.units.to_quantity()
        expected = u.Quantity([1, 2, 3], u.m)
        assert isinstance(result, u.Quantity)
        assert (result == expected).all()

    def test_unit(self, simple_data):
        s = pd.Series(simple_data)
        assert s.units.unit == u.m

    def test_to_si(self):
        s = pd.Series([1, 2, 3], dtype="unit[km]")
        result = s.units.to_si()
        expected = pd.Series([1000, 2000, 3000], dtype="unit[m]")
        tm.assert_series_equal(result, expected)

    def test_to_si_composite_unit(self):
        s = pd.Series([1, 2, 3], dtype="unit[km/h]")
        result = s.units.to_si()
        expected = pd.Series([1000 / 3600, 2000 / 3600, 3000 / 3600], dtype="unit[m/s]")
        tm.assert_series_equal(result, expected)

    def test_temperature(self):
        s = pd.Series([0, 100], dtype="unit[deg_C]")
        s_f = s.units.to("deg_F")
        s_f_expected = pd.Series([32, 212], dtype="unit[deg_F]")
        tm.assert_series_equal(s_f, s_f_expected)


class TestUnitsDataFrameAccessor(BaseOpsUtil):
    def test_df_to_si(self):
        df = pd.DataFrame(
            {
                "a": pd.Series([1, 2, 3], dtype="unit[km]"),
                "b": pd.Series([2, 3, 4], dtype="unit[hour]"),
            }
        )
        result = df.units.to_si()
        expected = pd.DataFrame(
            {
                "a": pd.Series([1000, 2000, 3000], dtype="unit[m]"),
                "b": pd.Series([7200, 10800, 14400], dtype="unit[s]"),
            }
        )
        tm.assert_frame_equal(result, expected)


class TestVarious(BaseExtensionTests):
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(
                1 * u.km, pd.Series(["1 m", "1000 m"], dtype="unit"), id="standard-unit"
            ),
            pytest.param(
                1 * u.imperial.ft,
                pd.Series(["1 m", "0.3048 m"], dtype="unit"),
                id="imperial-unit",
            ),
        ],
    )
    def test_concat_compatible(self, value, expected):
        """Test concatenation of Series with compatible units.

        Both units are of same physical type (length), expected values are converted to first unit, in this case meter.
        """
        s1 = pd.Series(["1 m"], dtype="unit")
        s2 = pd.Series([value], dtype="unit")
        concatenated = pd.concat([s1, s2]).reset_index(drop=True)
        tm.assert_series_equal(expected, concatenated)

    def test_concat_incompatible(self):
        """Test concatenation of Series with incompatible units.

        Both units are of different physical types (length vs speed), no conversion is done and dtype should be object.
        """
        s1 = pd.Series(["1 m"], dtype="unit")
        s2 = pd.Series(["1 m/s"], dtype="unit")
        concatenated = pd.concat([s1, s2]).reset_index(drop=True)
        expected = pd.Series([u.Quantity("1 m"), u.Quantity("1 m/s")], dtype=object)
        tm.assert_series_equal(expected, concatenated)

    def test_concat_no_unit(self):
        s1 = pd.Series(["1 m"], dtype="unit")
        s2 = pd.Series([2, 3])
        concatenated = pd.concat([s1, s2]).reset_index(drop=True)
        expected = pd.Series([u.Quantity("1 m"), 2, 3], dtype=object)
        tm.assert_series_equal(expected, concatenated)

    @pytest.mark.xfail(
        Version(pd.__version__).release < (3, 1, 0),
        reason="Test fails on pandas below 3.1.0, see pandas GH #62523",
    )
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(
                1 * u.km, pd.Series(["1 m", "1000 m"], dtype="unit"), id="standard-unit"
            ),
            pytest.param(
                1 * u.imperial.ft,
                pd.Series(["1 m", "0.3048 m"], dtype="unit"),
                id="imperial-unit",
            ),
        ],
    )
    def test_add_new_value_with_different_unit(self, value, expected):
        s1 = pd.Series(["1 m"], dtype="unit")
        s1.loc[1] = value
        tm.assert_series_equal(expected, s1)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(
                1 * u.km, pd.Series(["1000 m"], dtype="unit"), id="standard-unit"
            ),
            pytest.param(
                1 * u.imperial.ft,
                pd.Series(["0.3048 m"], dtype="unit"),
                id="imperial-unit",
            ),
        ],
    )
    def test_set_value_with_different_unit(self, value, expected):
        s1 = pd.Series(["1 m"], dtype="unit")
        s1[0] = value
        tm.assert_series_equal(expected, s1)

    def test_unique(self):
        s = pd.Series([1, np.nan, np.nan], dtype="unit[m]")
        unique = s.unique()
        expected = UnitsExtensionArray([1, np.nan], unit="m")
        assert unique._unit == expected._unit
        np.testing.assert_equal(expected._value, unique._value)

    @pytest.mark.parametrize(
        ("obj", "expected"),
        [
            pytest.param(1 * u.m, u.Quantity(1, u.m), id="Quantity"),
            pytest.param(
                UnitsExtensionArray([1, 2] * u.m),
                u.Quantity([1, 2], u.m),
                id="UnitsExtensionArray",
            ),
            pytest.param(
                pd.Series([1, 2], dtype="unit[m]"), u.Quantity([1, 2], u.m), id="Series"
            ),
            pytest.param(
                pd.Series([1e9, 2e9], dtype="timedelta64[ns]"),
                u.Quantity([1, 2], u.s),
                id="Timedelta Series",
            ),
            pytest.param([], u.Quantity([], ""), id="Empty List"),
            pytest.param(
                ["1 m", "2 m"], u.Quantity([1, 2], u.m), id="List of Strings with Units"
            ),
            pytest.param(
                [1 * u.m, 2 * u.m], u.Quantity([1, 2], u.m), id="List of Quantities"
            ),
            pytest.param(
                np.array([1 * u.m, 2 * u.m], dtype=object),
                u.Quantity([1, 2], u.m),
                id="Numpy Array of Quantities",
            ),
        ],
    )
    @pytest.mark.parametrize("copy", [True, False])
    def test_as_quantity(self, obj, expected, copy):
        # Convert the obj and check that the result is as expected
        result: u.Quantity = as_quantity(obj, copy=copy)
        np.testing.assert_equal(result, expected)

        # Check that always a copy is made when copy=True
        # We do not check the other case as a copy cannot always be prevented
        if copy:
            assert np.may_share_memory(result, expected) is False

    def test_imperial_units_not_globally_enabled(self):
        """Test that imperial units are not enabled globally."""
        with pytest.raises(ValueError, match="'ft' did not parse as unit"):
            u.Quantity("1 ft")

    def test_imperial_units_in_series(self):
        """Test that imperial units can be used in a Series."""
        pd.Series([1, 2, 3], dtype="unit[ft]")

    def test_imperial_units_conversion(self, data):
        """Test that ExtensionArray can be converted to imperial units."""
        result = data.to("ft")
        with u.imperial.enable():
            expected = UnitsExtensionArray(data.to_quantity().to("ft"))
        tm.assert_extension_array_equal(result, expected)


class TestArrayInterface:
    @pytest.mark.parametrize(
        ("copy", "dtype"),
        [
            (True, float),
            (False, float),
            (None, float),
            (True, "f"),
            (True, int),
            (None, int),
            (True, "i"),
        ],
    )
    def test_allowed_numeric_conversions(self, data, dtype, copy):
        result = np.array(data, dtype=dtype, copy=copy)
        assert np.array_equal(result, [1, 2] + 8 * [3])

    @pytest.mark.parametrize("copy", [True, None])
    @pytest.mark.parametrize("dtype", [object, None, "O"])
    def test_allowed_object_conversion(self, data, dtype, copy):
        result = np.array(data, copy=True)
        expected = np.array([1 * u.m, 2 * u.m] + 8 * [3 * u.m], dtype=object)
        assert np.array_equal(result, expected)

    @pytest.mark.parametrize("dtype", [int, None, object, "O", "i"])
    def test_disallowed_conversions(self, data, dtype):
        with pytest.raises(ValueError):
            np.array(data, dtype=dtype, copy=False)


class TestUfuncs:
    """Tests for __array_ufunc__ delegation to Quantity (GH#48)."""

    # Ufunc groups taken from astropy's registry, so that new astropy
    # additions get tested automatically. Sorted for deterministic test ids.

    # SINGLE ARGUMENT UFUNCS
    ONEARG_TEST_UFUNC = qh.helpers.onearg_test_ufuncs
    ANGLE_UFUNCS = (
        qh.helpers.radian_to_dimensionless_ufuncs
        + qh.helpers.degree_to_radian_ufuncs
        + qh.helpers.radian_to_degree_ufuncs
    )
    DIMENSIONLESS_UFUNCS = (
        qh.helpers.dimensionless_to_radian_ufuncs
        + qh.helpers.dimensionless_to_dimensionless_ufuncs
    )
    INVARIANT_UFUNCS = qh.helpers.invariant_ufuncs

    @pytest.mark.parametrize("ufunc", ONEARG_TEST_UFUNC)
    def test_onearg_test_ufuncs(self, ufunc):
        """ufuncs that do not care about the unit and do not return a Quantity"""
        q = [1, 2, 3] * u.m
        result = ufunc(pd.Series(q, dtype="unit"))
        expected = pd.Series(ufunc(q))
        tm.assert_series_equal(result, expected)

    @pytest.mark.parametrize("ufunc", ANGLE_UFUNCS)
    @pytest.mark.parametrize(
        "angles",
        [
            pytest.param([0, 30, 45, 60] * u.deg, id="deg"),
            pytest.param([0, np.pi / 6, np.pi / 4, np.pi / 3] * u.rad, id="rad"),
        ],
    )
    def test_angle_ufuncs(self, ufunc, angles):
        """ufuncs that accept any angle units"""
        result = ufunc(pd.Series(angles, dtype="unit"))
        expected = pd.Series(UnitsExtensionArray(ufunc(angles)))
        tm.assert_series_equal(result, expected)

    @pytest.mark.parametrize("ufunc", DIMENSIONLESS_UFUNCS)
    def test_dimensionless_ufuncs(self, ufunc):
        """ufuncs that accept only dimensionless Quantities"""
        # arccosh is only defined for values >= 1, the others accept (0, 1)
        values = [1.5, 2, 3] if ufunc is np.arccosh else [0.25, 0.5, 0.75]
        q = values * u.dimensionless_unscaled
        result = ufunc(pd.Series(q, dtype="unit"))
        expected = pd.Series(UnitsExtensionArray(ufunc(q)))
        tm.assert_series_equal(result, expected)

    @pytest.mark.parametrize("ufunc", INVARIANT_UFUNCS)
    def test_invariant_ufuncs(self, ufunc):
        """ufuncs that return a value with the same unit as the input"""
        if Version(np.__version__) >= Version("2.5.0") and ufunc in (
            np_umath.real,
            np_umath.imag,
        ):
            pytest.skip(
                f"{ufunc.__name__} requires complex Quantities, which are possible but not supported by UnitsExtensionArray"
            )
        q = [-1.5, 0, 2.5] * u.m
        result = ufunc(pd.Series(q, dtype="unit"))
        expected = pd.Series(UnitsExtensionArray(ufunc(q)))
        tm.assert_series_equal(result, expected)

    @pytest.mark.parametrize(
        ("ufunc", "arg", "expected"),
        [
            pytest.param(
                np.sqrt,
                [4, 9, 16] * u.m**2,
                [2, 3, 4] * u.m,
                id="sqrt",
            ),
            pytest.param(
                np.square,
                [2, 3, 4] * u.m,
                [4, 9, 16] * u.m**2,
                id="square",
            ),
            pytest.param(
                np.reciprocal,
                [0.5, 1, 2] * u.s,
                [2, 1, 0.5] * u.Hz,
                id="reciprocal",
            ),
            pytest.param(
                np.cbrt,
                [8, 64, 125] * u.m**3,
                [2, 4, 5] * u.m,
                id="cbrt",
            ),
            pytest.param(
                np_umath._ones_like,
                [1, 2, 3] * u.m,
                [1, 1, 1] * u.dimensionless_unscaled,
                id="ones_like",
            ),
        ],
    )
    def test_special_case_ufunc(self, ufunc, arg, expected):
        """ufuncs that return a value with a different unit than the input"""
        result = ufunc(pd.Series(arg, dtype="unit"))
        tm.assert_series_equal(result, pd.Series(expected, dtype="unit"))

    @pytest.mark.parametrize(
        ("ufunc", "arg", "expected"),
        [
            pytest.param(
                np.modf,
                [1.5, 2.5, 3.5] * u.dimensionless_unscaled,
                (
                    pd.Series([0.5, 0.5, 0.5], dtype="unit"),
                    pd.Series([1, 2, 3], dtype="unit"),
                ),
                id="modf",
            ),
            pytest.param(
                np.frexp,
                [1.5, 2.5, 3.5] * u.dimensionless_unscaled,
                (pd.Series([0.75, 0.625, 0.875]), pd.Series([1, 2, 2])),
                id="frexp",
            ),
        ],
    )
    def test_special_case_ufunc_two_results(self, ufunc, arg, expected):
        """Similar to test_special_case_ufunc for ufuncs that return a tuple of two results"""
        result = ufunc(pd.Series(arg, dtype="unit"))
        tm.assert_series_equal(result[0], expected[0], check_dtype=False)
        tm.assert_series_equal(result[1], expected[1], check_dtype=False)

    # TWO ARGUMENT UFUNCS
    TWOARG_DIMENSIONLESS_UFUNCS = (
        qh.helpers.two_arg_dimensionless_ufuncs + qh.helpers.twoarg_invtrig_ufuncs
    )
    TWOARG_INVARIANT_UFUNCS = qh.helpers.twoarg_invariant_ufuncs
    TWOARG_COMPARISON_UFUNCS = qh.helpers.twoarg_comparison_ufuncs

    @pytest.mark.parametrize("ufunc", TWOARG_DIMENSIONLESS_UFUNCS)
    def test_twoarg_dimensionless_ufuncs(self, ufunc):
        """ufuncs that accept only dimensionless Quantities"""
        q1 = [0.25, 0.5, 0.75] * u.dimensionless_unscaled
        q2 = [0.5, 0.25, 0.75] * u.dimensionless_unscaled
        result = ufunc(pd.Series(q1, dtype="unit"), pd.Series(q2, dtype="unit"))
        expected = pd.Series(UnitsExtensionArray(ufunc(q1, q2)))
        tm.assert_series_equal(result, expected)

    @pytest.mark.parametrize("ufunc", TWOARG_INVARIANT_UFUNCS)
    def test_twoarg_invariant_ufuncs(self, ufunc):
        """ufuncs that return a value with the same unit as the input"""
        q1 = [1, 2, 3] * u.m
        q2 = [4, 5, 6] * u.m
        result = ufunc(pd.Series(q1, dtype="unit"), pd.Series(q2, dtype="unit"))
        expected = pd.Series(UnitsExtensionArray(ufunc(q1, q2)))
        tm.assert_series_equal(result, expected)

    @pytest.mark.parametrize("ufunc", TWOARG_COMPARISON_UFUNCS)
    def test_twoarg_comparison_ufuncs(self, ufunc):
        """ufuncs that return a boolean array"""
        q1 = [1, 2, 3] * u.m
        q2 = [4, 2, 1] * u.m
        result = ufunc(pd.Series(q1, dtype="unit"), pd.Series(q2, dtype="unit"))
        expected = pd.Series(ufunc(q1, q2))
        tm.assert_series_equal(result, expected)

    @pytest.mark.parametrize(
        ("ufunc", "arg1", "arg2", "expected"),
        [
            pytest.param(
                np.multiply,
                pd.Series([1, 2, 3] * u.m, dtype="unit"),
                pd.Series([4, 5, 6] * u.m, dtype="unit"),
                pd.Series([4, 10, 18] * u.m**2, dtype="unit"),
                id="multiply",
            ),
            pytest.param(
                np.matmul,
                pd.Series([[1, 2], [3, 4]] * u.m, dtype="unit"),
                pd.Series([[5, 6], [7, 8]] * u.m, dtype="unit"),
                pd.Series([[19, 22], [43, 50]] * u.m**2, dtype="unit"),
                marks=pytest.mark.xfail(
                    reason="matmul for 2D dimensional array is not boxed into Series and requires __array_function__ support"
                ),
                id="matmul",
            ),
            pytest.param(
                np.vecdot,
                pd.Series([[1, 2], [3, 4]] * u.m, dtype="unit"),
                pd.Series([[5, 6], [7, 8]] * u.m, dtype="unit"),
                pd.Series([17, 53] * u.m**2, dtype="unit"),
                id="vecdot",
            ),
            pytest.param(
                np.vecmat,
                pd.Series([[1, 2], [3, 4]] * u.m, dtype="unit"),
                pd.Series([[5, 6], [7, 8]] * u.m, dtype="unit"),
                pd.Series([[19, 22], [43, 50]] * u.m**2, dtype="unit"),
                id="vecmat",
            ),
            pytest.param(
                np.matvec,
                pd.Series([[1, 2], [3, 4]] * u.m, dtype="unit"),
                pd.Series([5, 6] * u.m, dtype="unit"),
                pd.Series([17, 39] * u.m**2, dtype="unit"),
                id="matvec",
            ),
            pytest.param(
                np.divide,
                pd.Series([4, 10, 18] * u.m, dtype="unit"),
                pd.Series([1, 2, 3] * u.s, dtype="unit"),
                pd.Series([4, 5, 6] * u.m / u.s, dtype="unit"),
                id="divide",
            ),
            pytest.param(
                np.true_divide,
                pd.Series([4, 10, 18] * u.m, dtype="unit"),
                pd.Series([1, 2, 3] * u.s, dtype="unit"),
                pd.Series([4, 5, 6] * u.m / u.s, dtype="unit"),
                id="true_divide",
            ),
            pytest.param(
                np.power,
                pd.Series([2, 3, 4] * u.m, dtype="unit"),
                3,
                pd.Series([8, 27, 64] * u.m**3, dtype="unit"),
                id="power",
            ),
            pytest.param(
                np.ldexp,
                pd.Series([1, 2, 3] * u.m, dtype="unit"),
                pd.Series([2, 3, 4]),
                pd.Series([4, 16, 48] * u.m, dtype="unit"),
                id="ldexp",
            ),
            pytest.param(
                np.copysign,
                pd.Series([1, -2, 3] * u.m, dtype="unit"),
                pd.Series([1, 2, -3] * u.m, dtype="unit"),
                pd.Series([1, 2, -3] * u.m, dtype="unit"),
                id="copysign",
            ),
            pytest.param(
                np.floor_divide,
                pd.Series([4, 10, 18] * u.m, dtype="unit"),
                pd.Series([3, 4, 5] * u.m, dtype="unit"),
                pd.Series([1, 2, 3], dtype="unit"),
                id="floor_divide",
            ),
            pytest.param(
                np.heaviside,
                pd.Series([-1, 0, 1] * u.m, dtype="unit"),
                pd.Series([5, 6, 7] * u.dimensionless_unscaled, dtype="unit"),
                pd.Series([0, 6, 1] * u.dimensionless_unscaled, dtype="unit"),
                id="heaviside",
            ),
            pytest.param(
                np.float_power,
                pd.Series([2, 3, 4] * u.m, dtype="unit"),
                3,
                pd.Series([8, 27, 64] * u.m**3, dtype="unit"),
                id="float_power",
            ),
        ],
    )
    def test_twoarg_special_case_ufunc(self, ufunc, arg1, arg2, expected):
        """ufuncs that take two arguments and return a value with a different unit than the input"""
        result = ufunc(arg1, arg2)
        tm.assert_series_equal(result, expected)

    @pytest.mark.parametrize(
        ("ufunc", "arg1", "arg2", "expected"),
        [
            pytest.param(
                np.divmod,
                [4, 10, 18] * u.m,
                [3, 4, 5] * u.m,
                (
                    pd.Series([1, 2, 3], dtype="unit"),
                    pd.Series([1, 2, 3] * u.m, dtype="unit"),
                ),
                id="divmod",
            ),
        ],
    )
    def test_twoarg_special_case_ufunc_two_results(self, ufunc, arg1, arg2, expected):
        """Similar to test_twoarg_special_case_ufunc for ufuncs that return a tuple of two results"""
        result = ufunc(pd.Series(arg1, dtype="unit"), pd.Series(arg2, dtype="unit"))
        tm.assert_series_equal(result[0], expected[0], check_dtype=False)
        tm.assert_series_equal(result[1], expected[1], check_dtype=False)

    # Other tests
    @pytest.mark.parametrize("ufunc", ANGLE_UFUNCS)
    def test_incompatible_unit_raises(self, ufunc):
        lengths = pd.Series([1, 2] * u.m, dtype="unit")
        with pytest.raises(u.UnitsError):
            ufunc(lengths)

    def test_at_respects_readonly(self):
        """np.add.at writes in place; it must respect the read-only flag."""
        arr = pd.Series([0, 45, 90] * u.deg, dtype="unit").array
        arr._readonly = True
        with pytest.raises(ValueError, match="read-only"):
            np.add.at(arr, [0], 10 * u.deg)
        assert list(arr._value) == [0, 45, 90]


class TestValuesForJson:
    def test_simple_unit_strings(self, simple_data):
        result = simple_data._values_for_json()

        assert isinstance(result, np.ndarray)
        assert list(result) == ["1.0 m", "2.0 m", "3.0 m"]

    def test_compound_unit_strings(self):
        arr = UnitsExtensionArray([2.5, 10.0], u.km / u.s)
        result = arr._values_for_json()
        assert list(result) == ["2.5 km / s", "10.0 km / s"]

    def test_more_complex_compound_unit_strings(self):
        arr = UnitsExtensionArray([1.0, 5.0], u.erg / (u.cm**2 * u.s))
        result = arr._values_for_json()
        parsed = u.Quantity([u.Quantity(s) for s in result])
        np.testing.assert_allclose(parsed, arr.to_quantity())

    def test_missing_values_become_nan_string(self, data_missing):
        result = data_missing._values_for_json()

        assert result[0] == "nan m"
        assert result[1] == "1.0 m"

    def test_every_string_parses_back_to_the_original_quantity(self):
        arr = UnitsExtensionArray([1.0, 2.5, 100.0], u.km / u.s)
        parsed = u.Quantity([u.Quantity(s) for s in arr._values_for_json()])
        np.testing.assert_allclose(parsed, arr.to_quantity())

    def test_complex_unit_strings_parse_back_to_the_original_quantity(self):
        arr = UnitsExtensionArray([1.0, 2.5, 100.0], u.erg / (u.cm**2 * u.s))
        parsed = u.Quantity([u.Quantity(s) for s in arr._values_for_json()])
        np.testing.assert_allclose(parsed, arr.to_quantity())


class TestJsonRoundTrip:
    @pytest.mark.parametrize(
        "unit,values",
        [
            pytest.param(u.m, [1.0, 2.0, 3.0], id="simple"),
            pytest.param(u.km / u.s, [2.5, 10.0, 0.0], id="compound"),
            pytest.param(
                u.erg / (u.cm**2 * u.s * u.Hz),
                [1e-17, 3.6e-18, 0.0],
                id="spectral_flux_density",
            ),
            pytest.param(
                u.kg * u.m**2 / u.s**3,
                [1.0, 500.0, np.nan],
                id="power_watt_like",
            ),
            pytest.param(
                u.mol / (u.m**2 * u.s),
                [1e-6, 2.4e-5, 0.0],
                id="molar_flux",
            ),
            pytest.param(
                u.J / (u.kg * u.K),
                [4186.0, 2100.0, 0.0],
                id="specific_heat_capacity",
            ),
            pytest.param(
                u.erg * u.cm**3 / (u.s * u.sr * u.Hz**2),
                [1.0, 2.0, 3.0],
                id="deeply_nested_compound",
            ),
            pytest.param(u.dimensionless_unscaled, [1.0, 2.0, 3.0], id="dimensionless"),
            pytest.param(u.deg_C, [20.0, -5.0, 100.0], id="deg_C"),
        ],
    )
    def test_convert_to_json_and_back_various_units(self, unit, values):
        expected = pd.Series(UnitsExtensionArray(values, unit), name="quantity")

        json_str = expected.to_frame().to_json()
        result = pd.read_json(StringIO(json_str))["quantity"].astype("unit")

        tm.assert_series_equal(result, expected)
        assert result.array.dtype == expected.array.dtype

    def test_convert_to_json_and_back_with_nan(self):
        expected = pd.Series(
            UnitsExtensionArray([1.0, np.nan, 3.0], u.m), name="quantity"
        )

        json_str = expected.to_frame().to_json()
        result = pd.read_json(StringIO(json_str))["quantity"].astype("unit")

        tm.assert_series_equal(result, expected)
        assert result.array.dtype == expected.array.dtype

    @pytest.mark.xfail(
        Version(pd.__version__).release < (3, 1, 0),
        reason="Test fails on pandas below 3.1.0, see pandas GH #65127",
    )
    def test_convert_series_directly_to_json_and_back(self):
        expected = pd.Series(UnitsExtensionArray([1.0, 2.0, 3.0], u.m))

        json_str = expected.to_json()
        result = pd.read_json(StringIO(json_str), typ="series", dtype=expected.dtype)

        tm.assert_series_equal(result, expected, check_names=False)
        assert result.array.dtype == expected.array.dtype


class TestAssertEqual:
    def test_equal(self):
        a = pd.Series([1, 2, 3], dtype="unit[m]")
        tm.assert_series_equal(a, a)

    @pytest.mark.xfail(
        Version(pd.__version__).release < (3, 1, 0),
        reason="Double iteration in assert_almost_equal - fixed in pandas GH #68927",
    )
    def test_within_tolerance(self):
        a = pd.Series([1, 2, 3], dtype="unit[m]")
        b = pd.Series([1, 2, 3.0001], dtype="unit[m]")
        tm.assert_series_equal(a, b, atol=1e-3)

    @pytest.mark.xfail(
        Version(pd.__version__).release < (3, 1, 0),
        reason="Double iteration in assert_almost_equal - fixed in pandas GH #68927",
    )
    def test_within_tolerance_unit_aware(self):
        a = pd.Series([1, 2, 3], dtype="unit[m]")
        b = pd.Series([1, 2, 3.0001], dtype="unit[m]")
        # atol of 1 mm is 0.001 m, so this should pass
        tm.assert_series_equal(a, b, atol=1 * u.mm)

        # atol of 1 nm is 1e-9 m, so this should fail
        with pytest.raises(AssertionError, match="Series values are different"):
            tm.assert_series_equal(a, b, atol=1 * u.nm)

    @pytest.mark.xfail(
        Version(pd.__version__).release < (3, 1, 0),
        reason="Double iteration in assert_almost_equal - fixed in pandas GH #68927",
    )
    def test_different_values(self):
        a = pd.Series([1, 2, 3], dtype="unit[m]")
        b = pd.Series([1, 2, 4], dtype="unit[m]")
        with pytest.raises(AssertionError, match="Series values are different"):
            tm.assert_series_equal(a, b)

    def test_different_unit(self):
        a = pd.Series([1, 2, 3], dtype="unit[m]")
        b = pd.Series([1, 2, 3], dtype="unit[s]")
        with pytest.raises(AssertionError, match='Attribute "dtype" are different'):
            tm.assert_series_equal(a, b)
