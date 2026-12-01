# Third-party software

lunad's binary packages (the Python wheels) contain the third-party software below, compiled in and unmodified. Each
is under its own licence; nothing in lunad's licence limits your rights under them. Their texts are in
[licenses/](licenses/), and each binary package carries them.

| Software | Version | Licence | Text | Source code |
|---|---|---|---|---|
| nanobind (the Python module `lunad._lunad`) | 3.1.0 | BSD-3-Clause | `licenses/nanobind-BSD-3-Clause.txt` | https://github.com/wjakob/nanobind/releases/tag/v3.1.0 |
| robin-map (within nanobind) | nanobind 3.1.0's | MIT | `licenses/robin-map-MIT.txt` | https://github.com/Tessil/robin-map |
| GCC's runtime libraries libstdc++ and libgcc (linked statically into the Python module) | the building GCC's (manylinux_2_28's for the Linux wheels) | GPL-3.0 with the GCC Runtime Library Exception 3.1 | `licenses/GCC-Runtime-Library-Exception-3.1.txt` | https://gcc.gnu.org/ |

The Python module compiles lunad's scalar duals alone, without Eigen; numpy is not in the package: the package uses the
one the user has installed. The library itself is header-only: a program that includes its vector duals or Jacobians
compiles Eigen's headers into itself, and carries Eigen's notices (MPL-2.0, with a few files under Apache-2.0 and
BSD-3-Clause: Eigen's own `COPYING` files).

A dependency added to a binary package is added here in the same change, with its licence's text in `licenses/`.
