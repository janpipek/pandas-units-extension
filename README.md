# Extension pandas dtype and array for physical units

This python package extends the popular data science library [pandas](https://github.com/pandas-dev/pandas/) with the physical units of the astrophysics library [astropy](https://www.astropy.org/). The package is compatible with modern pandas, although some features are only working with pandas version 3.0 or an upcoming pandas release.

## History

Originally created for PyCon CZ 2019 (and later BI Fórum Budapest / PyData Cambridge the same year) by Jan Pipek.
Updated to be compatible with modern pandas since 2025 by Julian Harbeck during the RACCOON project at Technische Universität Berlin.

## Installation

```bash
pip install pandas-units-extensions
```

For development, check one of the following guides depending on the environment manager, the authors recommend either `uv` or `pixi`:

<details><summary>pip</summary>
<p>

Install an editable version of the library into your current (virtual) environment with:

```bash
pip install -e .
```

</p>
</details> 

<details><summary>uv</summary>
<p>

`uv` is the defacto replacement for `pip` as a package manager with much higher speed.
It features a universal lockfile [uv.lock](uv.lock) ensuring the same (developer) environment on all systems.
The dependency resolution comes from the general [pyproject.toml](pyproject.toml), additional tool configuration might be added there.
`uv` documentation and guides for installation and development can be found at
https://docs.astral.sh/uv/.

Some examples of using `uv`:

- Install and update virtual environment:
  ```bash
  uv sync
  ```
- Run tests:
  ```bash
  uv run pytest tests
  ```
- Run `pre-commit` for linting and formatting:
  ```bash
  uv run pre-commit run --all-files 
  ```

</p>
</details> 

<details><summary>Pixi</summary>
<p>

`pixi` is a package management tool similar to `uv`, but build upon the conda package system instead of PyPI.
Its main features are multiple environments (e.g. different python versions or nightly builds) and a task system, see examples down below.
The `pixi` configuration and definition of envs and tasks is done in the [pixi.toml](pixi.toml) file and from that the [pixi.lock](pixi.lock) file is created.
`pixi` documentation and guides for installation and development can be found at https://pixi.prefix.dev/.

Some examples of using `pixi`:

- Show environments with their dependencies and if they are installed:
  ```bash
  pixi info
  ```
- Install an environment, name provided through the `-e` flag:
  ```bash
  pixi install -e py315
  ```
- Install all environments:
  ```bash
  pixi install --all
  ```
- Update environments (ues `-e` with name for just one environment):
  ```bash
  pixi update
  ```
- List all tasks:
  ```bash
  pixi task list
  ```
  Currently the following tasks are defined:
  ```
  Task      Description
  test      Run pytest test suite, defaults to target all tests in tests/
  test-all  Run task 'test' for all environments, hides traceback, but shows summary
  typing    Run pre-commit for automatic formatting
  ```
- Run test suite through `test` task, defaults to use `py315` environment:
  ```bash
  pixi run test
  ```
- Run test suite in another environment through `test` task with `-e` flag:
  ```bash
  pixi run -e pandas-nightly test
  ```
- To run the test suite with additional pytest flags use `--` after the task name (this separates task arguments from arguments just passed through to the underlying command), here to filter for test with the keyword expression `-k TestUfuncs`:
  ```bash
  pixi run test -- -k TestUfuncs
  ```
- Run test suite in all environments through `test-all` task (reduced output, to keep better overview, no traceback on errors, but summary on ):
  ```bash
  pixi run test-all
  ```
- Run `pre-commit` for linting and formatting through `pre-commit` task:
  ```bash
  pixi run pre-commit
  ```

</p>
</details> 


## Examples

```python
>>> import pandas as pd
>>> import pandas_units_extension as pue

>>> temps = pd.DataFrame({
        "city": ["Prague", "Kathmandu", "Catania", "Boston"],
        "temperature": pd.Series([20, 22, 31, 16], dtype="unit[deg_C]")
    })
>>> temps["temperature"].units.to("deg_F")
0    68.0 deg_F
1    71.6 deg_F
2    87.8 deg_F
3    60.8 deg_F
Name: temperature, dtype: unit[deg_F]


>>> df = pd.DataFrame({
        "distance": pd.Series([10, 12, 22, 18], dtype="unit[km]"),
        "time": pd.Series([50, 60, 120, 108], dtype="unit[min]")
    })
>>> speed = df["distance"] / df["time"]
>>> speed.units.to_si()
0     3.333333333333334 m / s
1     3.333333333333334 m / s
2    3.0555555555555554 m / s
3    2.7777777777777777 m / s
dtype: unit[m / s]
```

See [doc/units.ipynb](doc/units.ipynb) for more.

## Links

- <https://www.astropy.org/>
- <https://pint.readthedocs.io/en/0.10.1/pint-pandas.html> - Another library supporting units inside pandas.
