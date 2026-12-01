# Contributing to lunad

Thank you for your interest. Bug reports, functions that lunad differentiates wrongly or slowly, questions and ideas
are all welcome, as issues.

## Issues

- Report a bug: a short program that shows it, the compiler and its version, lunad's version and what you expected.
- lunad is forward-mode differentiation for code generic over its scalar, on the host and on CUDA devices; ideas are
  weighed by what they would do for such code, and by whether they keep the values bitwise those of `double`.
- Security issues never go into a public issue: see [SECURITY.md](SECURITY.md).

## Pull requests

For now lunad takes no pull requests from outside Luna Space, and they are closed unmerged. If you would like to
contribute code, say so in an issue or write to info@lunaspace.eu first. A contribution then needs Luna Space's
contributor licence agreement, accepted once: the [Individual Contributor Licence Agreement](cla/individual.md) on your
own behalf, or the [Entity Contributor Licence Agreement](cla/entity.md) from your organisation if you contribute as
part of your work for it. You keep the copyright in your contributions; the agreement gives Luna Space a licence to use
them, including on terms other than the Mozilla Public License 2.0, and in return every public release that contains
them stays available under the MPL-2.0 or another open-source licence.

## Building and testing

lunad is a header-only C++23 library; its vector duals use Eigen 5. The compilers are GCC 16 (`g++-16` on the path, or
a build of it in `LUNAD_GCC_ROOT`) and Clang 22, and for the device tests CUDA 13's nvcc.

```bash
bash tools/check.sh        # the full gate: GCC, Clang, the sanitizers, CUDA (where nvcc is installed),
                           # clang-format, the licence notices and clang-tidy
bash tools/check.sh gate   # one build and its tests alone
cmake --preset gate && cmake --build --preset gate && ctest --preset gate
```

## Writing a change

- **Tests.** Every change comes with its tests, in `tests/` (Catch2; device code in `tests/cuda/`). The tests are
  compiled without floating-point contraction, so their bitwise comparisons hold on every machine.
- **Style.** `.clang-format` and `.clang-tidy` decide: Allman braces, spaces inside brackets, types in `CamelCase`,
  functions and variables in `snake_case`. No exceptions and no allocation in code meant for devices.
- **Licence notice.** Each new source file starts with the MPL-2.0 notice of the existing files; the gate checks it.
- **Dependencies and other people's code.** The library depends on Eigen alone. A new dependency, or code taken from
  another project, is discussed in an issue first: it must be under a licence compatible with the MPL-2.0, and it is
  identified as third-party work when you submit it (section 5 of the agreement).
- **Text.** British spelling in anything a user reads ("licence", "behaviour"); LF line endings.
- **Pull requests.** One change each, with a description of what changed and why, and for a change to the
  arithmetic, its effect on the values (rule 1) and on speed.

## Conduct

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md). Report a breach to info@lunaspace.eu.
