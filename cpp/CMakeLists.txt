cmake_minimum_required(VERSION 3.20)
project(iopt_core VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# A pip build (scikit-build-core sets SKBUILD) makes only the Python module.
if(DEFINED SKBUILD)
  set(_iopt_pip ON)
else()
  set(_iopt_pip OFF)
endif()
option(IOPT_BUILD_PYTHON "Build the pybind11 module iopt_core" ${_iopt_pip})
if(_iopt_pip)
  set(IOPT_BUILD_TESTS OFF)
endif()
option(IOPT_BUILD_TESTS "Build the GoogleTest suite" ON)
option(IOPT_BUILD_BENCH "Build the Google Benchmark micro-benchmarks" OFF)
option(IOPT_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(IOPT_TSAN "Build with ThreadSanitizer (not together with IOPT_SANITIZE)" OFF)
option(IOPT_WERROR "Treat compiler warnings as errors" OFF)

find_package(Threads REQUIRED)

# The engine is header-only: include/iopt/*.hpp.
add_library(iopt_core_headers INTERFACE)
target_include_directories(iopt_core_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(iopt_core_headers INTERFACE Threads::Threads)
# No fused multiply-add contraction, so the C++ and NumPy engines do the same arithmetic.
target_compile_options(iopt_core_headers INTERFACE -ffp-contract=off)

add_library(iopt_warnings INTERFACE)
target_compile_options(iopt_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
                                               -Wold-style-cast)
if(IOPT_WERROR)
  target_compile_options(iopt_warnings INTERFACE -Werror)
endif()
if(IOPT_SANITIZE)
  target_compile_options(iopt_warnings INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer
                                                 -fno-sanitize-recover=all)
  target_link_options(iopt_warnings INTERFACE -fsanitize=address,undefined)
endif()
if(IOPT_TSAN)
  target_compile_options(iopt_warnings INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(iopt_warnings INTERFACE -fsanitize=thread)
endif()

include(FetchContent)

if(IOPT_BUILD_PYTHON)
  find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(iopt_core MODULE src/bindings.cpp)
  target_link_libraries(iopt_core PRIVATE iopt_core_headers)
  target_compile_definitions(iopt_core PRIVATE IOPT_VERSION="${PROJECT_VERSION}")
  install(TARGETS iopt_core LIBRARY DESTINATION .)
endif()

if(IOPT_BUILD_TESTS)
  enable_testing()
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  add_executable(iopt_tests tests/test_rng.cpp tests/test_sim.cpp tests/test_engine.cpp)
  target_link_libraries(iopt_tests PRIVATE iopt_core_headers iopt_warnings GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(iopt_tests)
endif()

if(IOPT_BUILD_BENCH)
  FetchContent_Declare(
    benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)
  add_executable(iopt_bench bench/bench_engine.cpp)
  target_link_libraries(iopt_bench PRIVATE iopt_core_headers iopt_warnings benchmark::benchmark_main)
endif()
