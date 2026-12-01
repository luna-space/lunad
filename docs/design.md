# lunad's design

lunad is forward-mode automatic differentiation by dual numbers, for C++23 code that is generic over its scalar
type: the same function computes values in `double` and derivatives with `Dual`. It is header-only; the scalar duals
need nothing but the standard library, and the vector duals, the Jacobians and the derivatives in one call need Eigen 5.
This document gives the rules the headers implement and cite by number: the arithmetic (1) to (4), seeding and reading
derivatives (5) to (7), and rules 1 to 5.

## Dual numbers

`Dual< V, G >` holds a value `v` and a derivative part `d` with one column for each independent variable. `V` is a
scalar (`double`, `float`, or a dual itself) or, for vector duals, a fixed-size Eigen vector; `G` is the storage policy
of the columns (below). Arithmetic follows the chain rule:

```
(1)  (u ± w).d = u.d ± w.d
(2)  (u · w).d = u.v w.d + w.v u.d
(3)  (u / w).d = (u.d − q w.d) / w.v,   q = u.v / w.v
(4)  g(u).d   = g'(u.v) u.d              for an elementary function g
```

The elementary functions and their derivatives:

| g | g' |
|---|---|
| `sqrt(u)` | `1 / (2 sqrt(u))`, computed `0.5 / sqrt(u)` (the same bits) |
| `cbrt(u)` | `1 / (3 cbrt(u)²)` |
| `sin, cos, tan` | `cos(u), −sin(u), 1 + tan(u)²` |
| `asin, acos, atan` | `1 / sqrt(1 − u²), −1 / sqrt(1 − u²), 1 / (1 + u²)` |
| `exp, log` | `exp(u), 1 / u` |
| `abs(u)` | `±1` by the sign of `u.v` (`+1` at `0` and `−0`) |
| `atan2(y, x)` | `(x dy − y dx) / (x² + y²)` |
| `pow(u, p)`, constant `p` | `p u^(p − 1)` |
| `pow(u, w)`, variable `w`, `u > 0` | `w u^(w − 1) du + u^w log(u) dw` |
| `sinh, cosh, tanh` | `cosh(u), sinh(u), 1 − tanh(u)²` |
| `square, cube` | `2u, 3u²`; values bitwise `u·u` and `(u·u)·u` |

**The rules:**

1. **Values bitwise.** A dual's value part is computed with exactly the operations of the plain computation in the
   same order, so the value of a dual result is bitwise the `double` result of the same code (with floating-point
   contraction off, `-ffp-contract=off`, as it should be for any code compared bit for bit). A program may run in
   duals and keep the values it had in `double`.
2. **Comparisons on values.** Comparisons compare value parts and give a mask (`bool` for the built-in types);
   `select( mask, a, b )` chooses between whole duals without a branch, and is the way to write a conditional on data
   that the derivatives must follow.
3. **Decisions on primal values.** `primal( x )` is the innermost value (the `double` inside nested duals): a
   decision that must not depend on derivatives, such as an integrator's step-size control, is taken on it.
4. **Constants, and no silent conversions.** A dual converts implicitly from its value type and its primal type
   (exactly: no derivative); operations with such constants scale or pass the derivative part without converting the
   constant to a dual. Integers convert only explicitly (`D{ 0 }`, which Eigen writes), so `x * 2` does not compile:
   write `2.0`. Other floating-point types are refused (`double` for a `float`-based dual), so no narrowing hides.
5. **Singular points.** At a point where the derivative is infinite (`sqrt` at 0, `asin` at ±1) the value is
   computed and the derivative is not finite; near such a point both are accurate.

**Nesting** gives higher derivatives: `Dual< Dual< double, Static< 1 > >, Static< 1 > >` carries a second derivative,
`Dual< Dual< double, Static< n > >, Static< n > >` a Hessian (seed both levels with the same variables).

## Storage

The storage policy `G` decides where the columns live and how many there are:

| `G` | Columns | Storage | Where |
|---|---|---|---|
| `Static< N >` | `N`, fixed at compile time | a `std::array` | host and device; no allocation |
| `Bounded< Max >` | `n ≤ Max`, set at run time | a `std::array` of `Max`, the count beside it | host and device; no allocation |
| `Dynamic` | any number, set at run time | a `std::vector` | host only (`dynamic.hpp`) |

Operands may have different column counts (run-time storage): the missing columns are zero, so a constant (no
columns) combines with a variable without special cases. The three policies give bitwise the same results. `Static`
is the fastest and the one to use where the count is known; `Bounded` keeps device code and small functions free of
allocation where it is known at run time alone; `Dynamic` is for many columns on the host.

## Scalar types

Code generic over its scalar `T` uses the operators, the constants of `T`'s primal type (`2.0 * x`), and lunad's
functions: `sqrt`, `cbrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `log`, `abs`, `pow`,
`sinh`, `cosh`, `tanh`, `square`, `cube`, `select` and `primal`, called as `lunad::sqrt( x )`, or unqualified in a namespace with
`using lunad::sqrt;` (for `double`, argument-dependent lookup does not find them, and the C library's `::sqrt` would
win over a using-directive). The concept `lunad::Real< T >` states what such code may assume.

A scalar type is one for which `lunad::RealTraits< T >` is specialised: `double`, `float` and every `Dual` are. A
user's own scalar type (an interval, a SIMD lane type) joins by specialising it with the functions above; the
hyperbolic functions and `pow` with a variable exponent are optional (not in `Real`), so a type without them is still
a scalar, and those functions alone refuse it.

## Vector duals

`Dual< Eigen::Matrix< S, M, 1 >, G >` (`VectorDual< S, M, G >`) holds a value vector and one contiguous `M × columns`
Jacobian: a structure of arrays, for code where a whole Jacobian is an operand. Linear maps and sums act on both
parts:

```
(7)  (A u).v = A u.v,   (A u).d = A u.d;   (u + w).d = u.d + w.d,   (c u).d = c u.d
```

so that a state transition matrix composes by one matrix product. A function of the elements works on
`Vector< Dual< S, G >, M >`, an array of structures; `to_elements` and `from_elements` convert exactly.

## Seeding and reading back

```
(5)  variable i of n:  v = x,  d = e_i  (column i one, the others zero)
(6)  the Jacobian of y = f( x ):  row i is y[i].d
```

`Dual::variable( x, i, n )` (or `variable( x, i )` for `Static`) makes variable `i`; `seed< D >( x, first )` makes a
vector of variables in columns `first ...`; `values( y )`, `jacobian( y )` and `gradient( y )` read the result back.

## Derivatives in one call

`jacobian( f, x... )`, `gradient( f, x... )` and `derivative( f, x )` (`derivatives.hpp`) call a generic function
once with its inputs seeded, each input in its own columns of a `Static` dual, and return the value and one block per
input: a scalar, a gradient vector or a Jacobian matrix by the shapes of the input and the output. `constant( x )`
passes an input through without differentiating it. The cost is that of seeding by hand; there is no heap.

## Eigen

`eigen.hpp` specialises `Eigen::NumTraits` for scalar duals, so that Eigen's fixed-size vectors and matrices of duals
work, and Eigen's products and sums of duals with their primal type (a `Matrix3d` times a vector of duals). Eigen's
reductions (`dot`, `squaredNorm`) may sum in another order for `double`, which it vectorises, than for duals, so the
values of a reduction may differ in their last bits between the two; code that relies on rule 1 writes those sums
out.

## Device code

Everything but `dynamic.hpp`, `derivatives.hpp` and `format.hpp` is written for CUDA device code too (`LUNAD_HD`,
which is `__host__ __device__` under nvcc): no allocation, no exceptions, no virtual calls, fixed-size Eigen types. A
function generic over its scalar runs in a kernel with `Static` or `Bounded` duals and gives bitwise the host's
results where it uses `+ − × /` and `sqrt` alone, with contraction off on both sides (nvcc's `--fmad=false`); the
other elementary functions are the device library's, which may differ from the host's in the last bit. The tests run
scalar duals on a device, with `Static` and with `Bounded` storage: the two-body acceleration's Jacobian, bitwise the
host's, and every elementary function, to the last bits the two libraries differ by (the `cuda` preset, nvcc 13 with
GCC 16).
