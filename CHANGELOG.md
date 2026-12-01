# Changelog

Every version of lunad, the newest first. The equations and rules are those of [docs/design.md](docs/design.md).

## 0.2.0 (2026-12-01)

Python, the documentation, and the hyperbolic functions.

- **The hyperbolic functions and a variable exponent**: `sinh`, `cosh`, `tanh`, and `pow( x, y )` with a dual exponent
  (`x > 0`; [docs/design.md](docs/design.md) (4)), for every dual on the host and the device. They are optional members
  of `RealTraits`: a scalar type of the user's without them is still `Real`. The device's test now runs every
  elementary function against the host.
- **Python** (`pip install lunad`, the package `lunad`): `lunad.Dual`, a dual with any number of columns (C++'s
  `Dual< double, Dynamic >`, nanobind), with Python's operators (`**` for a constant or dual exponent, or a constant
  base), comparisons on values, `repr`, `str` and `format`; lunad's functions for duals and floats (`lunad.sqrt`,
  `lunad.atan2`, ...); the methods numpy calls on arrays of duals (`np.sqrt`, `np.sin`, ...), so that numpy functions
  run on them; and, in Python, `jacobian( f, *x )`, `gradient`, `derivative`, `constant`, `seed`, `values` and
  `derivatives`, with the C++ shapes. Linux wheels for CPython 3.12 to 3.14 (cibuildwheel), published to PyPI by trusted publishing.
- **The guide** ([docs/guide](docs/guide/README.md)): getting started in C++ and Python, generic code in C++
  (conditionals, storage, Hessians by nested duals, vector duals and Jacobians, device code), Python, and a reference
  of every type and function. Its code is four programs in [examples/](examples), in C++ and Python, which the tests
  build, run and check; `tools/check_docs.py` (in the gate and the CI) keeps the quoted code equal to them.
- **The documentation site**, [lunad.readthedocs.io](https://lunad.readthedocs.io): the guide, the design and this
  changelog as Sphinx builds them from the repository's Markdown, and the Python API from its docstrings;
  `tools/check.sh site` builds it, every warning an error, as the CI does.

## 0.1.0 (2026-12-01)

The first release: the automatic differentiation of Luna Space's flight dynamics engine, as a library of its own.

- `Dual< V, G >`: forward-mode duals with the storage policies `Static< N >`, `Bounded< Max >` and `Dynamic`; the
  chain rule (1) to (4) for the arithmetic and the elementary functions (`sqrt`, `cbrt`, `sin`, `cos`, `tan`, `asin`,
  `acos`, `atan`, `atan2`, `exp`, `log`, `abs`, `pow`, `square`, `cube`), values bitwise those of the plain computation
  (rule 1), comparisons on values and `select` (rule 2), `primal` (rule 3); nested duals for higher derivatives.
- The `Real` concept and `RealTraits`, by which a user's own scalar type joins.
- Vector duals (`VectorDual`): a value vector and one contiguous Jacobian, linear maps (7), `to_elements` and
  `from_elements`; Eigen's `NumTraits` for duals; `seed`, `values`, `jacobian` and `gradient` (5), (6).
- Derivatives in one call: `jacobian( f, x... )`, `gradient( f, x... )`, `derivative( f, x )`, `constant( x )`.
- `std::format` for duals (`format.hpp`).
- Device code (`LUNAD_HD`): the scalar duals checked on a CUDA device against the host, bit for bit (the `cuda`
  preset).
