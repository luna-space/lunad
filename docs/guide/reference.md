# Reference

## C++

Namespace `lunad`; header-only. The headers marked *device* are callable from CUDA device code (`LUNAD_HD`).

| Header | Contents |
|---|---|
| `lunad/dual.hpp` (device) | `Dual< V, G >`; `ConstantOf` |
| `lunad/storage.hpp` (device) | `Static< N >`, `Bounded< Max >`, their storage, `DerivativePolicy` |
| `lunad/dynamic.hpp` | `Dynamic` (the heap), host only |
| `lunad/real.hpp` (device) | `Real`, `RealTraits`, `PrimalOf`, `MaskOf`, the elementary functions, `select`, `primal` |
| `lunad/eigen.hpp` (device) | Eigen's `NumTraits` for duals, `Vector< T, N >`, `Matrix< T, R, C >` |
| `lunad/vector_dual.hpp` (device) | the vector dual `Dual< Eigen::Matrix< S, M, 1 >, G >`, `VectorDual`, `to_elements`, `from_elements` |
| `lunad/jacobian.hpp` (device) | `seed`, `values`, `jacobian( y )`, `gradient( y )` |
| `lunad/derivatives.hpp` | `jacobian( f, x... )`, `gradient( f, x... )`, `derivative( f, x )`, `constant`, `Constant` |
| `lunad/format.hpp` | `std::formatter` for scalar duals: `value [d0, d1, ...]` |
| `lunad/lunad.hpp` | all of the above |
| `lunad/config.hpp` | `LUNAD_HD` |

**`Dual< T, G >`** (scalar `T`: `double`, `float`, or a dual):

| Member | |
|---|---|
| `v`, `d` | the value, and the derivative columns (`d[i]`, `d.size()`) |
| `Dual( T )`, `Dual( primal )` | implicit, exact: a constant (no columns, or `Static`'s zeros) |
| `Dual( int )` | explicit only: `x * 2` does not compile, write `2.0` |
| `variable( value, i, n )` | variable `i` of `n` columns (`n` = N for `Static< N >`, at most `Max` for `Bounded< Max >`) |
| `variable( value, i )` | `Static< N >` only: variable `i` of `N` |
| `columns()` | the number of derivative columns |
| `+ - * /`, `+= -= *= /=`, unary `-` | the chain rule (design.md (1) to (3)), with duals and with constants of `T` or the primal type |
| `< <= > >= == !=` | the values compared, a `MaskOf< T >` (`bool`) |

**Functions** (`T` any `Real`): `sqrt`, `cbrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `exp`, `log`, `abs`,
`square`, `cube` of `T`; `atan2( y, x )`; `pow( x, p )` with a constant `p` of the primal type; `select( mask, a, b )`;
`primal( x )` (the innermost `double`). Where `T` has them (`double`, `float`, every dual): `sinh`, `cosh`, `tanh`, and
`pow( x, y )` with a variable exponent `y` of type `T`, `x > 0`.

**Vectors** (`lunad/jacobian.hpp`): `seed< D >( x, first = 0, columns = 0 )` (a `Vector< D, M >` of variables in columns
`first ...`; `columns` for run-time storage, `first + M` by default), `values( y )`, `jacobian( y )` (`M × columns`),
`gradient( y )` (a `Static` scalar's columns as a vector).

**In one call** (`lunad/derivatives.hpp`): `jacobian( f, x... )` returns a tuple: the value, then one block per input
that is not a `constant( x )`; a scalar or a `Vector< double, n >` input, a scalar or a fixed-size vector output: block
`double`, `Vector< double, n >`, `Vector< double, m >` or `Matrix< double, m, n >`.

## Python

The package `lunad`:

| Name | |
|---|---|
| `Dual( value, derivatives=[] )` | a dual of any number of columns |
| `Dual.variable( value, i, n )` | variable `i` of `n` |
| `x.value`, `x.derivatives`, `x.columns` | the value, the columns (a numpy array, a copy), their number |
| `+ - * /`, `x ** y` (`y` a constant, or a dual and `x > 0`), `c ** x`, `-x`, `abs( x )` | the chain rule, with duals and numbers |
| `< <= > >= == !=` | the values compared: a `bool` |
| `repr`, `str`, `format( x, spec )` | `Dual(1.5, [1.0])`, `1.5 [1]`, the spec on every number |
| `x.sqrt()`, `x.sin()`, ... `x.arctan2( y )` | the methods numpy calls on arrays of duals |
| `sqrt`, `cbrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `exp`, `log`, `abs`, `sinh`, `cosh`, `tanh`, `square`, `cube` | of a dual or a float |
| `atan2( y, x )`, `pow( x, y )` | of duals or floats (for a dual exponent `y`, `x > 0`) |
| `jacobian( f, *x )` | the value and one block per input: float, vector or matrix by the shapes |
| `gradient( f, *x )`, `derivative( f, x )` | `jacobian`, for a scalar function, for a scalar input |
| `constant( x )` | an input passed through, not differentiated |
| `seed( x, first=0, columns=None )` | an array of variables in columns `first ...` |
| `values( y )`, `derivatives( y, columns=None )` | a dual's, or an array's, values and derivatives (a vector, or a matrix row by row) |
| `__version__` | the version |

The rules behind all of it, and the equations the code cites: [docs/design.md](../design.md).
