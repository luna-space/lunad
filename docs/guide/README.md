# The lunad guide

lunad differentiates code that is written once for any scalar type: run with `double`, a function computes its value;
run with lunad's dual numbers, it computes the same value, to the bit, and its derivatives with it. It is forward-mode
automatic differentiation, from C++ (header-only, C++23; on the host and in CUDA kernels) or Python (`pip install
lunad`).

Every snippet in this guide is a region of a program in [examples/](../../examples), which the tests build, run and
check; `tools/check_docs.py` keeps the quoted code equal to those programs.

| Page | What it covers |
|---|---|
| [Getting started](getting-started.md) | Installing; a first derivative in C++ and in Python, by hand and in one call |
| [Generic code in C++](cpp.md) | Writing for any scalar; conditionals; the storage policies; Hessians by nested duals; vector duals, Eigen and Jacobians; device code |
| [Python](python.md) | `lunad.Dual`, lunad's functions, numpy arrays of duals, Jacobians in one call, seeding by hand |
| [Reference](reference.md) | Every type and function, in both languages |

The rules the code follows, with the equations the headers cite, are [docs/design.md](../design.md).
