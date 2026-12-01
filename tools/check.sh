#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# The gate: run it before committing, chained with the commit. GCC at -O2 with assertions, Clang, Clang with the
# address and undefined-behaviour sanitizers, each built and tested; the CUDA tests where nvcc is installed (skipped
# without it); clang-format, the licence notices and clang-tidy (every translation unit: the tests, the examples, the
# Python module and one per header); the guide's quoted code against its examples; the documentation site where
# .venv-docs is installed. `tools/check.sh <preset>` builds and tests one preset alone. The gate and clang presets
# build the Python module with .venv-python (README, "Build and test").
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:-all}"
failed=()

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

source_files() {
    git ls-files --cached --others --exclude-standard -- 'include/*.hpp' 'tests/*.cpp' 'tests/*.hpp' 'tests/*.cu' \
        'examples/*.cpp' 'python/src/*.cpp'
}

run_preset() {
    local p="$1"
    step "preset $p"
    if cmake --preset "$p" >/dev/null && cmake --build --preset "$p" && ctest --preset "$p" | tail -3; then
        :
    else
        failed+=("preset:$p")
    fi
}

# The device tests: with the cuda preset's nvcc (CMakePresets.json), skipped where it is not installed.
run_cuda() {
    local nvcc
    nvcc="$(python3 -c 'import json; p = json.load(open("CMakePresets.json")); print(next(c["cacheVariables"]["CMAKE_CUDA_COMPILER"] for c in p["configurePresets"] if c["name"] == "cuda"))')"
    if [[ ! -x "$nvcc" ]]; then
        step "preset cuda"
        echo "skipped: no $nvcc"
        return
    fi
    run_preset cuda
}

run_format() {
    step "clang-format"
    mapfile -t files < <(source_files)
    if ! clang-format-22 --dry-run --Werror "${files[@]}"; then
        failed+=("format")
        echo "fix with: clang-format-22 -i \$(git ls-files -co --exclude-standard 'include/*.hpp' 'tests/*.cpp' 'tests/*.hpp' 'tests/*.cu' 'examples/*.cpp' 'python/src/*.cpp')"
    fi
}

run_licence() {
    step "licence notices"
    local missing=()
    while IFS= read -r f; do
        head -4 "$f" | grep -q 'SPDX-License-Identifier: MPL-2.0' || missing+=("$f")
    done < <(git ls-files --cached --others --exclude-standard -- 'include/*.hpp' 'tests/*.cpp' 'tests/*.hpp' \
        'tests/*.cu' 'examples/*.cpp' 'examples/*.py' 'tools/*.sh' 'tools/*.py' 'CMakeLists.txt' 'cmake/*.cmake' \
        'cmake/*.in' '.github/*.yml' 'python/*.cpp' 'python/*.py' 'python/CMakeLists.txt' 'pyproject.toml' 'docs/*.py' \
        '.readthedocs.yaml')
    if ((${#missing[@]})); then
        printf 'without the MPL-2.0 notice: %s\n' "${missing[@]}"
        failed+=("licence")
    fi
}

run_tidy() {
    step "clang-tidy (the clang preset's compile database)"
    mapfile -t tus < <(python3 - <<'PY'
import json
for e in json.load(open("build/clang/compile_commands.json")):
    f = e["file"]
    if "/_deps/" not in f and "/.venv" not in f:  # nanobind's sources, from .venv-python
        print(f)
PY
)
    echo "${#tus[@]} translation units"
    if ! run-clang-tidy-22 -quiet -p build/clang "${tus[@]}" >build/clang-tidy.log 2>&1; then
        grep -E 'warning:|error:' build/clang-tidy.log | sort -u | head -50
        failed+=("tidy")
    fi
}

run_docs() {
    step "the guide's code (tools/check_docs.py)"
    python3 tools/check_docs.py || failed+=("docs")
}

# The documentation site (Read the Docs' build, docs/conf.py) into build/site, every warning an error; with the tools of
# docs/requirements.txt in .venv-docs (uv venv --python 3.12 .venv-docs; uv pip install --python .venv-docs/bin/python
# -r docs/requirements.txt), skipped without them.
run_site() {
    step "the documentation site (Sphinx)"
    if [[ ! -x .venv-docs/bin/sphinx-build ]]; then
        echo "skipped: no .venv-docs"
        return
    fi
    rm -rf build/site
    .venv-docs/bin/sphinx-build -W --keep-going -q -b html docs build/site || failed+=("site")
}

case "$mode" in
    all) run_preset gate; run_preset clang; run_preset asan; run_cuda; run_format; run_licence; run_docs; run_site; run_tidy ;;
    format) run_format ;;
    licence) run_licence ;;
    cuda) run_cuda ;;
    docs) run_docs ;;
    site) run_site ;;
    *)   run_preset "$mode" ;;
esac

step "summary"
if ((${#failed[@]})); then
    printf 'FAILED: %s\n' "${failed[*]}"
    exit 1
fi
echo "all checks passed"
