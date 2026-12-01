# Getting started

## Installing

**C++.** lunad is header-only. With CMake, fetch it and link `lunad::lunad` (Eigen 5.0.1 is fetched with it unless your
project has an `Eigen3::Eigen` target):

```cmake
include(FetchContent)
FetchContent_Declare(lunad GIT_REPOSITORY https://github.com/luna-space/lunad GIT_TAG v0.2.0)
FetchContent_MakeAvailable(lunad)
target_link_libraries(your_target PRIVATE lunad::lunad)
```

or `cmake --install` a checkout and `find_package( lunad )`. It needs a C++23 compiler (GCC 15 or 16, Clang 22) and,
for device code, nvcc 13. The scalar duals (`lunad/dual.hpp`) need the standard library alone; the vector duals and
the Jacobians need Eigen 5.

**Python.** `pip install lunad` installs the Linux wheels (CPython 3.12 to 3.14, x86-64), with numpy. From a source
checkout, `pip install .` builds the module (scikit-build-core, CMake and a C++23 compiler).

## A first derivative in C++

Write the function once, for any scalar type `T` that satisfies `lunad::Real`, with lunad's functions (`lunad::sin`,
`lunad::sqrt`, ...) in place of the standard library's:

<!-- example: examples/getting_started.cpp#function -->
```cpp
// f( x, y ) = x sin( y ) + sqrt( x^2 + y^2 ), for any scalar type T: double, a dual, a dual of duals.
template< lunad::Real T >
T f( const T& x, const T& y )
{
    return x * lunad::sin( y ) + lunad::sqrt( lunad::square( x ) + lunad::square( y ) );
}
```

Run it with `double` and it computes the value. Run it with duals, each input a variable with its own derivative
column, and it computes the value and the derivatives:

<!-- example: examples/getting_started.cpp#by-hand -->
```cpp
// x and y as variables 0 and 1 of 2: derivative columns e_0 and e_1.
using D = lunad::Dual< double, lunad::Static< 2 > >;
const D x = D::variable( 3.0, 0 );
const D y = D::variable( 4.0, 1 );
const D z = f( x, y );
std::println( "f = {:.6f}, df/dx = {:.6f}, df/dy = {:.6f}", z.v, z.d[0], z.d[1] );
// The value is the double computation's, to the bit.
const bool same = z.v == f( 3.0, 4.0 );
```

```
f = 2.729593, df/dx = -0.156802, df/dy = -1.160931
```

`Dual< double, Static< 2 > >` carries two derivative columns, fixed at compile time; `variable( value, i )` is
variable `i`. `z.v` is the value, `z.d[i]` the derivative with respect to variable `i`. The value is computed with
exactly the operations of the `double` computation, so it is the same to the bit: a program can switch to duals and
keep its numbers.

**In one call**, `lunad::jacobian` seeds the inputs, calls the function once and returns the value and a derivative
block for each input (a number for a scalar input and output, a vector or a matrix otherwise):

<!-- example: examples/getting_started.cpp#one-call -->
```cpp
// The same in one call: the value, then one block per input (here scalars: df/dx, df/dy).
const auto [value, df_dx, df_dy] =
    lunad::jacobian( []( const auto& a, const auto& b ) { return f( a, b ); }, 3.0, 4.0 );
```

## A first derivative in Python

The same function in Python, with lunad's functions, runs on floats and on `lunad.Dual`:

<!-- example: examples/getting_started.py#function -->
```python
# f( x, y ) = x sin( y ) + sqrt( x^2 + y^2 ), with lunad's functions: on floats or on duals.
def f(x, y):
    return x * lunad.sin(y) + lunad.sqrt(x * x + y * y)
```

<!-- example: examples/getting_started.py#by-hand -->
```python
# x and y as variables 0 and 1 of 2.
x = lunad.Dual.variable(3.0, 0, 2)
y = lunad.Dual.variable(4.0, 1, 2)
z = f(x, y)
print(f"f = {z.value:.6f}, df/dx = {z.derivatives[0]:.6f}, df/dy = {z.derivatives[1]:.6f}")
assert z.value == f(3.0, 4.0)  # the float computation's value, to the bit
```

<!-- example: examples/getting_started.py#one-call -->
```python
# The same in one call: the value, then one block per input.
value, df_dx, df_dy = lunad.jacobian(f, 3.0, 4.0)
```

Python's own `math` functions refuse duals (they would take the value and drop the derivatives): use lunad's, or
numpy's on arrays of duals ([Python](python.md)).

Next: [generic code in C++](cpp.md), or [Python](python.md).
