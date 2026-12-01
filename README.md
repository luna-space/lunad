# lunad

Forward-mode automatic differentiation by dual numbers, for C++23 code that is generic over its scalar type, on the
host and in CUDA kernels, and for Python functions. By Luna Space.

The documentation site: [lunad.readthedocs.io](https://lunad.readthedocs.io).

- `Dual< V, G >`: a value and its derivatives, with the storage of the derivative columns chosen by a policy:
  `Static< N >` (fixed, no allocation), `Bounded< Max >` (counted at run time, no allocation) or `Dynamic` (heap).
- **Values bitwise those of `double`**: a dual's value is computed with exactly the plain computation's operations, so
  a program run in duals keeps the values it had in `double`.
- Nested duals for second derivatives and Hessians; vector duals (a value vector and one contiguous Jacobian) for
  linear maps and state transition matrices; Eigen's fixed-size vectors and matrices of duals.
- Derivatives in one call: `lunad::jacobian( f, x, y )` gives the value and a derivative block for each input.
- Device code: the duals with `Static` or `Bounded` storage are written for CUDA kernels too; the scalar duals are
  tested on a device, their results bitwise the host's where only `+ − × /` and `sqrt` are used.
- Header-only C++23; the scalar duals need the standard library alone, the vector duals and the Jacobians Eigen 5.
- Python (`pip install lunad`): `lunad.Dual` and lunad's functions for Python functions, numpy arrays of duals, and
  `lunad.jacobian( f, x, y )` in one call.

## Use

```cpp
#include <lunad/derivatives.hpp>
#include <lunad/dual.hpp>
#include <lunad/eigen.hpp>

// A function generic over its scalar type: the two-body acceleration a = -mu r / |r|^3.
const auto acceleration = []( const auto& r, const auto& mu )
{
    using T = std::remove_cvref_t< decltype( r[0] ) >;
    const T r2 = lunad::square( r[0] ) + lunad::square( r[1] ) + lunad::square( r[2] );
    return lunad::Vector< T, 3 >{ ( -mu / ( r2 * lunad::sqrt( r2 ) ) ) * r };
};

// The value and one derivative block per input: da/dr ( 3 x 3 ) and da/dmu ( 3 ).
const lunad::Vector< double, 3 > r{ 7000.0, 1000.0, -500.0 };
const auto [a, da_dr, da_dmu] = lunad::jacobian( acceleration, r, 398600.4415 );

// By hand: x as variable 0 of 1, then any expression of it.
using D = lunad::Dual< double, lunad::Static< 1 > >;
const D x = D::variable( 0.5, 0 );
const D y = lunad::sin( x ) * lunad::exp( x ); // y.v = sin( 0.5 ) e^0.5, y.d[0] = ( cos + sin )( 0.5 ) e^0.5
```

(`examples/readme.cpp`, which the tests build, run and check.) In Python:

```python
import numpy as np
import lunad

def acceleration(r, mu):
    return -mu / np.sum(r * r) ** 1.5 * r   # numpy on floats, or on arrays of duals

value, da_dr, da_dmu = lunad.jacobian(acceleration, np.array([7000.0, 1000.0, -500.0]), 398600.4415)
```
 Generic code calls lunad's functions, `lunad::sqrt( x )`
or `sqrt( x )` after `using lunad::sqrt;`, so that the same code runs in `double`, in duals and in duals of duals.
[docs/design.md](docs/design.md) gives the rules: the chain rule, the storage policies, comparisons and `select`,
vector duals, Eigen and device code.

## Install

**Python**: `pip install lunad` (Linux wheels for CPython 3.12 to 3.14, with numpy), or from a source checkout
`pip install .` (scikit-build-core, CMake, a C++23 compiler).

**C++**: header-only. With CMake, `add_subdirectory` or `FetchContent` of this repository (Eigen 5.0.1 is fetched where the
project has no `Eigen3::Eigen` target), or `cmake --install` it and `find_package( lunad )` (an installed Eigen 5
then); link `lunad::lunad`. A C++23 compiler: GCC 15 or 16, Clang 22; for device code, nvcc 13.

```cmake
include(FetchContent)
FetchContent_Declare(lunad GIT_REPOSITORY https://github.com/luna-space/lunad GIT_TAG v0.2.0)
FetchContent_MakeAvailable(lunad)
target_link_libraries(your_target PRIVATE lunad::lunad)
```

## Build and test

```bash
bash tools/check.sh            # the gate: GCC, Clang, the sanitizers, CUDA (where nvcc is installed), clang-format,
                               # the licence notices, clang-tidy
bash tools/check.sh gate       # one build and its tests (GCC)
```

The presets are in `CMakePresets.json`: `gate` and `clang` (with the Python module and its tests, from
`.venv-python`: `uv venv --python 3.12 .venv-python; uv pip install --python .venv-python/bin/python nanobind==3.1.0
numpy`), `asan`, and `cuda` (nvcc 13.5 with GCC 16; the device tests skip where no device is present).

## Documentation

- [The guide](docs/guide/README.md): getting started in C++ and Python, generic code in C++ (storage, Hessians, vector
  duals, device code), Python (`lunad.Dual`, numpy, Jacobians), and a reference of every type and function, with
  examples ([examples/](examples)) that the tests build, run and check.
- [docs/design.md](docs/design.md): the rules, with the equations the headers cite.
- [CHANGELOG.md](CHANGELOG.md): every version's changes.

## Status

In development: the API may still change before 1.0. lunad was extracted from Luna Space's flight dynamics
engine, where it computes state transition matrices and the Jacobians of orbit determination and trajectory
optimisation. [LUNOPT](https://github.com/luna-space/lunopt), Luna Space's sparse SQP, builds problems' derivatives on
dual numbers too.

## Licence

lunad is free software under the [Mozilla Public License 2.0](LICENSE): use it in any program, open or proprietary;
changes to lunad's own files are shared under the same licence when you distribute them. Copyright © 2026 Luna Space
Ltd. Contributing: [CONTRIBUTING.md](CONTRIBUTING.md); conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md); security
reports: [SECURITY.md](SECURITY.md).
