# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# The Python bindings: the extension module _lunad (nanobind), the package lunad, and their tests. Needs a Python 3.12+
# with development headers and nanobind (the presets use the repository's .venv-python: uv venv --python 3.12
# .venv-python; uv pip install --python .venv-python/bin/python nanobind==3.1.0 numpy).
find_package(Python 3.12 COMPONENTS Interpreter Development.Module)
if(NOT Python_FOUND)
    message(WARNING "LUNAD_PYTHON: no Python 3.12+ with development headers; the bindings are not built")
    return()
endif()
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _nanobind_missing)
if(_nanobind_missing)
    message(WARNING "LUNAD_PYTHON: nanobind is not installed for ${Python_EXECUTABLE}; the bindings are not built")
    return()
endif()
find_package(nanobind CONFIG REQUIRED)

set(_package "${PROJECT_BINARY_DIR}/python/lunad")
# Its own domain: another project's module may bind lunad's types too, and both load in one process.
nanobind_add_module(_lunad NB_STATIC NB_DOMAIN lunad src/module.cpp)
target_link_libraries(_lunad PRIVATE lunad::lunad)
target_compile_features(_lunad PRIVATE cxx_std_23)
set_target_properties(_lunad PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${_package}")
target_compile_definitions(_lunad PRIVATE LUNAD_VERSION="${PROJECT_VERSION}")
# The derivative parts as the C++ tests compute them: no floating-point contraction (the values have none to contract).
target_compile_options(_lunad PRIVATE -ffp-contract=off)
if(DEFINED _lunad_warnings)
    target_compile_options(_lunad PRIVATE ${_lunad_warnings})
endif()
# A GCC newer than the system's has a libstdc++ newer than the one Python may have loaded already (numpy): linked into
# the module, its symbols hidden.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_link_options(_lunad PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL)
    # GCC optimising sees nanobind's casters' std::optional members as maybe uninitialised where they are inlined into
    # the bindings: false positives in nanobind's code paths.
    target_compile_options(_lunad PRIVATE -Wno-maybe-uninitialized)
endif()
# nanobind's headers as system headers, so that lunad's warnings apply to the bindings only.
set_target_properties(nanobind-static PROPERTIES SYSTEM ON)
configure_file("lunad/__init__.py" "${_package}/__init__.py" COPYONLY)

if(SKBUILD)
    install(TARGETS _lunad LIBRARY DESTINATION lunad)
endif()

if(LUNAD_BUILD_TESTS)
    add_test(NAME "lunad: Python"
        COMMAND "${Python_EXECUTABLE}" -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -v)
    set_tests_properties("lunad: Python" PROPERTIES ENVIRONMENT "PYTHONPATH=${PROJECT_BINARY_DIR}/python")
    # The guide's Python examples (docs/guide), each a program that checks its own answer.
    foreach(_example IN ITEMS getting_started numpy_arrays)
        add_test(NAME "lunad: example ${_example}.py"
            COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/examples/${_example}.py")
        set_tests_properties("lunad: example ${_example}.py" PROPERTIES
            ENVIRONMENT "PYTHONPATH=${PROJECT_BINARY_DIR}/python")
    endforeach()
endif()
