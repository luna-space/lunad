# Generic code in C++

## Writing for any scalar

A function generic over its scalar `T` may use the arithmetic operators between `T`s, constants of `T`'s primal type
(`2.0 * x`, not `2 * x`: integers do not convert implicitly), comparisons, and lunad's functions: `sqrt`, `cbrt`, `sin`,
`cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `log`, `abs`, `pow` (a constant exponent), `square`, `cube`,
`select` and `primal`. The concept `lunad::Real< T >` states exactly this; `double`, `float` and every dual satisfy it.
They also have `sinh`, `cosh`, `tanh` and `pow( x, y )` with a variable exponent (`x > 0`), which a scalar type of
your own may leave out.

Call the functions qualified, `lunad::sqrt( x )`, or unqualified in a namespace that has `using lunad::sqrt;`: for
`double`, argument-dependent lookup finds nothing, and a using-directive (`using namespace lunad;`) would let the C
library's `::sqrt( double )` win. Prefer `square( x )` and `cube( x )` to `pow`: they are the products, bitwise, and their
derivatives are cheaper.

**Conditionals on data** use `select`, which keeps the derivative of the branch chosen; a comparison gives a mask
(`bool` for `double` and the duals):

<!-- example: examples/generic.cpp#select -->
```cpp
// A soft-clipped value: x below 1, 2 - 1 / x above. The comparison gives a mask (bool for double and duals), and
// select keeps the derivative of the branch taken: no `if` on the data.
template< lunad::Real T >
T clipped( const T& x )
{
    return lunad::select( x < 1.0, x, 2.0 - 1.0 / x );
}
```

A decision that must not depend on derivatives (a step size, a tolerance) is taken on `lunad::primal( x )`, the
innermost `double`.

## Storage

The derivative columns of `Dual< T, G >` live where the policy `G` says:

| `G` | Columns | Use |
|---|---|---|
| `Static< N >` | `N`, at compile time | the fastest; on the host and on a device |
| `Bounded< Max >` | up to `Max`, set at run time | no allocation: on a device, in small functions called often |
| `Dynamic` | any number, set at run time | the heap; host only (`lunad/dynamic.hpp`) |

With run-time storage, `variable( value, i, n )` sets the count; operands with fewer columns read the missing ones as
zero, so constants mix freely with variables. The three give the same bits:

<!-- example: examples/generic.cpp#storage -->
```cpp
// The number of variables known at run time only: Bounded< 8 > (no allocation, up to 8) or Dynamic (the heap).
using B = lunad::Dual< double, lunad::Bounded< 8 > >;
using H = lunad::Dual< double, lunad::Dynamic >;
const std::size_t n = 2;
const B zb = f( B::variable( 3.0, 0, n ), B::variable( 4.0, 1, n ) );
const H zh = f( H::variable( 3.0, 0, n ), H::variable( 4.0, 1, n ) );
// Every policy gives the same bits.
const bool same = zb.v == zh.v && zb.d[0] == zh.d[0] && zb.d[1] == zh.d[1];
```

## Second derivatives

A dual of duals carries second derivatives: seed both levels with the same variables, and the outer derivatives of the
inner derivative columns are the Hessian.

<!-- example: examples/generic.cpp#hessian -->
```cpp
// Duals of duals: the inner level's columns are the gradient, the outer level's the gradient again, and the
// outer derivatives of the inner ones the Hessian. Both levels seeded with the same variables.
using D1 = lunad::Dual< double, lunad::Static< 2 > >;
using D2 = lunad::Dual< D1, lunad::Static< 2 > >;
const D2 x = D2::variable( D1::variable( 3.0, 0 ), 0 );
const D2 y = D2::variable( D1::variable( 4.0, 1 ), 1 );
const D2 z = f( x, y );
const double value = lunad::primal( z ); // z.v.v
const double f_x = z.v.d[0];
const double f_xx = z.d[0].d[0];
const double f_xy = z.d[0].d[1]; // = z.d[1].d[0]
const double f_yy = z.d[1].d[1];
std::println( "f = {:.6f}, f_x = {:.6f}, Hessian [[{:.6f}, {:.6f}], [., {:.6f}]]", value, f_x, f_xx, f_xy, f_yy );
```

## Vectors, Eigen and Jacobians

`lunad/eigen.hpp` lets Eigen's fixed-size vectors and matrices hold duals (`lunad::Vector< D, 3 >` is
`Eigen::Matrix< D, 3, 1 >`). `seed< D >( x )` makes a vector of variables, `jacobian( y )` reads a result's derivatives
back as a matrix (row `i`: the derivatives of `y[i]`), `values( y )` its values and `gradient( y )` a scalar's
derivatives as a vector.

A **vector dual** (`VectorDual< S, M, G >`, `lunad/vector_dual.hpp`) holds a value vector and one contiguous Jacobian,
where a function of the elements holds a dual per element. A linear map acts on a vector dual by one matrix product on
the value and one on the Jacobian, which is how state transition matrices compose; `from_elements` and `to_elements`
convert:

<!-- example: examples/generic.cpp#vector -->
```cpp
// A function of a vector, its Jacobian read back: seed, then jacobian( y ) (row i: the derivatives of y[i]).
using D3 = lunad::Dual< double, lunad::Static< 3 > >;
const lunad::Vector< double, 3 > r0{ 1.0, 2.0, 2.0 };
const auto r = lunad::seed< D3 >( r0 );
const lunad::Vector< D3, 3 > unit =
    r / lunad::sqrt( lunad::square( r[0] ) + lunad::square( r[1] ) + lunad::square( r[2] ) );
const Eigen::Matrix3d d_unit = lunad::jacobian( unit ); // ( I - u u^T ) / |r|

// A vector dual: one value vector and one contiguous Jacobian; a linear map acts on both by one product each.
const lunad::VectorDual< double, 3, lunad::Static< 3 > > u = lunad::from_elements( unit );
const Eigen::Matrix3d rotation{ { 0.0, -1.0, 0.0 }, { 1.0, 0.0, 0.0 }, { 0.0, 0.0, 1.0 } };
const auto turned = rotation * u; // turned.v = A u.v, turned.d = A u.d
```

Eigen's own reductions (`dot`, `squaredNorm`) may sum in a different order for `double`, which Eigen vectorises, than for
duals: where the values must stay bitwise equal, write such sums out, as above.

## Device code

The duals with `Static` or `Bounded` storage, the `Real` functions, the vector duals and the Jacobians are written for
CUDA kernels too (`LUNAD_HD`: `__host__ __device__` under nvcc). A function generic over its scalar runs in a kernel
unchanged; with `+ − × /` and `sqrt` alone, and contraction off on both sides (`--fmad=false`, `-ffp-contract=off`), the
device gives the host's bits. lunad's tests run the two-body acceleration's Jacobian on a device, with both storage
policies, against the host (the `cuda` preset).

## Derivatives in one call

`lunad::jacobian( f, x... )` (`lunad/derivatives.hpp`, host code) takes doubles and fixed-size vectors of doubles,
seeds each in columns of its own of a `Static` dual, calls `f` once and returns the value and one block per input;
`lunad::constant( x )` passes an input through undifferentiated, `gradient` and `derivative` are the same call for a
scalar function and a scalar input. `f` must return a scalar or a fixed-size vector, not an Eigen expression that
refers to its locals.
