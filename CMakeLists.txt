# SPDX-License-Identifier: MPL-2.0
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
# not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
cmake_minimum_required(VERSION 3.30)
project(lunad
    VERSION 0.2.0
    DESCRIPTION "lunad: forward-mode automatic differentiation by dual numbers, for host and CUDA device code"
    LANGUAGES CXX)

option(LUNAD_BUILD_TESTS "Build lunad's tests" ${PROJECT_IS_TOP_LEVEL})
option(LUNAD_FETCH_EIGEN "Fetch Eigen 5.0.1 where no Eigen3::Eigen target exists" ON)
option(LUNAD_WERROR "Warnings as errors in lunad's own targets" OFF)
option(LUNAD_CUDA "Build the CUDA tests (needs a CUDA compiler; run where a device is present)" OFF)
option(LUNAD_PYTHON "Build the Python bindings (needs Python 3.12+ with nanobind)" OFF)
set(LUNAD_SANITIZE "" CACHE STRING "Sanitizers for the tests, e.g. address,undefined")

include(FetchContent)

# Eigen (for vector duals, the Eigen traits, the Jacobians and the derivatives in one call; dual.hpp, real.hpp and
# storage.hpp need none): the including project's Eigen3::Eigen target where it has one, else Eigen 5.0.1 (MPL-2.0)
# pinned by its hash, else an installed Eigen 5. Header-only: Eigen's own CMake project is not configured.
set(_lunad_eigen Eigen3::Eigen)
if(NOT TARGET Eigen3::Eigen)
    if(LUNAD_FETCH_EIGEN)
        FetchContent_Declare(Eigen
            URL      https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
            URL_HASH SHA256=e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
            DOWNLOAD_EXTRACT_TIMESTAMP ON
            SOURCE_SUBDIR do-not-configure)
        FetchContent_MakeAvailable(Eigen)
        add_library(lunad_eigen INTERFACE)
        target_include_directories(lunad_eigen SYSTEM INTERFACE "${eigen_SOURCE_DIR}")
        set(_lunad_eigen lunad_eigen)
    else()
        find_package(Eigen3 5 REQUIRED CONFIG)
    endif()
endif()

# The library: header-only, C++23.
include(GNUInstallDirs)
add_library(lunad INTERFACE)
add_library(lunad::lunad ALIAS lunad)
target_include_directories(lunad INTERFACE "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
                                           "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_features(lunad INTERFACE cxx_std_23)
target_link_libraries(lunad INTERFACE "$<BUILD_INTERFACE:${_lunad_eigen}>" "$<INSTALL_INTERFACE:Eigen3::Eigen>")

# cmake --install: the headers and lunadConfig.cmake, for find_package( lunad ) and the target lunad::lunad.
option(LUNAD_INSTALL "Install the headers and the CMake package" ${PROJECT_IS_TOP_LEVEL})
if(LUNAD_INSTALL AND NOT SKBUILD)
    include(CMakePackageConfigHelpers)
    set(_lunad_cmake_dir "${CMAKE_INSTALL_DATADIR}/cmake/lunad") # header-only: architecture-independent
    install(TARGETS lunad EXPORT lunadTargets)
    install(DIRECTORY include/lunad DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    install(EXPORT lunadTargets NAMESPACE lunad:: DESTINATION "${_lunad_cmake_dir}")
    configure_package_config_file(cmake/lunadConfig.cmake.in "${PROJECT_BINARY_DIR}/lunadConfig.cmake"
                                  INSTALL_DESTINATION "${_lunad_cmake_dir}")
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/lunadConfigVersion.cmake"
                                     COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
    install(FILES "${PROJECT_BINARY_DIR}/lunadConfig.cmake" "${PROJECT_BINARY_DIR}/lunadConfigVersion.cmake"
            DESTINATION "${_lunad_cmake_dir}")
endif()

if(LUNAD_BUILD_TESTS)
    enable_testing()
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    # No FMA contraction, no fast-math: the tests' bitwise comparisons hold on every machine.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
    if(LUNAD_SANITIZE)
        add_compile_options(-fsanitize=${LUNAD_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
        add_link_options(-fsanitize=${LUNAD_SANITIZE})
        add_compile_definitions(_GLIBCXX_ASSERTIONS)
    endif()

    FetchContent_Declare(Catch2
        URL      https://github.com/catchorg/Catch2/archive/refs/tags/v3.16.1.tar.gz
        URL_HASH SHA256=d16bd1b8b2364918bd472cb216394acb93bde6784890df0d91bccfb3f28d777d
        DOWNLOAD_EXTRACT_TIMESTAMP ON
        SYSTEM)
    FetchContent_MakeAvailable(Catch2)
    list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
    include(Catch)

    set(_lunad_warnings -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Wundef)
    if(LUNAD_WERROR)
        list(APPEND _lunad_warnings -Werror)
    endif()

    # Each header compiles on its own.
    file(GLOB _lunad_headers CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/include/lunad/*.hpp")
    set(_lunad_header_tus "")
    foreach(_h IN LISTS _lunad_headers)
        get_filename_component(_name "${_h}" NAME_WE)
        set(_tu "${PROJECT_BINARY_DIR}/headers/${_name}.cpp")
        file(CONFIGURE OUTPUT "${_tu}" CONTENT "#include \"lunad/${_name}.hpp\"\n")
        list(APPEND _lunad_header_tus "${_tu}")
    endforeach()
    add_library(lunad_headers OBJECT ${_lunad_header_tus})
    target_link_libraries(lunad_headers PRIVATE lunad::lunad)
    target_compile_options(lunad_headers PRIVATE ${_lunad_warnings})

    add_executable(lunad_tests tests/test_dual.cpp tests/test_storage.cpp tests/test_vector_dual.cpp
        tests/test_derivatives.cpp tests/test_format.cpp)
    target_link_libraries(lunad_tests PRIVATE lunad::lunad Catch2::Catch2WithMain)
    target_compile_options(lunad_tests PRIVATE ${_lunad_warnings})
    catch_discover_tests(lunad_tests TEST_PREFIX "lunad: " DISCOVERY_MODE PRE_TEST)

    # The README's example and the guide's (docs/guide), each a program that checks its own answer.
    add_executable(lunad_readme examples/readme.cpp)
    target_link_libraries(lunad_readme PRIVATE lunad::lunad)
    target_compile_options(lunad_readme PRIVATE ${_lunad_warnings})
    add_test(NAME "lunad: the README's example" COMMAND lunad_readme)
    foreach(_example IN ITEMS getting_started generic)
        add_executable(lunad_example_${_example} examples/${_example}.cpp)
        target_link_libraries(lunad_example_${_example} PRIVATE lunad::lunad)
        target_compile_options(lunad_example_${_example} PRIVATE ${_lunad_warnings})
        add_test(NAME "lunad: example ${_example}.cpp" COMMAND lunad_example_${_example})
    endforeach()

    # Device code: the kernels by nvcc (FMA contraction off, so that the device's results are bitwise the host's), the
    # test by the host compiler, which never sees CUDA.
    if(LUNAD_CUDA)
        enable_language(CUDA)
        # CMake 4.2 does not yet know that nvcc 13 accepts -std=c++23; the flag given until it does.
        if(NOT CMAKE_CUDA23_STANDARD_COMPILE_OPTION)
            set(CMAKE_CUDA23_STANDARD_COMPILE_OPTION "-std=c++23")
            set(CMAKE_CUDA23_EXTENSION_COMPILE_OPTION "-std=c++23")
        endif()
        find_package(CUDAToolkit REQUIRED)
        add_library(lunad_cuda_kernels STATIC tests/cuda/dual_kernels.cu)
        target_link_libraries(lunad_cuda_kernels PUBLIC lunad::lunad CUDA::cudart)
        # Eigen's constexpr functions are called from device code (--expt-relaxed-constexpr), as in any Eigen kernel.
        target_compile_options(lunad_cuda_kernels PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;-Xcompiler=-ffp-contract=off;--expt-relaxed-constexpr>)
        set_target_properties(lunad_cuda_kernels PROPERTIES CUDA_STANDARD 23 CUDA_STANDARD_REQUIRED ON)
        add_executable(lunad_cuda_tests tests/cuda/test_dual_cuda.cpp)
        target_link_libraries(lunad_cuda_tests PRIVATE lunad_cuda_kernels Catch2::Catch2WithMain)
        target_compile_options(lunad_cuda_tests PRIVATE ${_lunad_warnings})
        catch_discover_tests(lunad_cuda_tests TEST_PREFIX "lunad: " DISCOVERY_MODE PRE_TEST)
    endif()
endif()

if(LUNAD_PYTHON)
    add_subdirectory(python)
endif()
