cmake_minimum_required(VERSION 3.20)
project(autodub_cpp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -Wall -Wextra -mavx2 -mfma)
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(SNDFILE REQUIRED IMPORTED_TARGET sndfile)
pkg_check_modules(FFTW3F REQUIRED IMPORTED_TARGET fftw3f)
find_package(Eigen3 QUIET)
find_package(Threads REQUIRED)

# Core C++20 static library
add_library(autodub_core STATIC
    cpp/src/util/simd.cpp
    cpp/src/util/thread_pool.cpp
    cpp/src/audio/buffer.cpp
    cpp/src/audio/ring.cpp
    cpp/src/audio/codec_io.cpp
    cpp/src/audio/mix.cpp
    cpp/src/dsp/fades.cpp
    cpp/src/dsp/elastic.cpp
    cpp/src/dsp/stft.cpp
    cpp/src/dsp/wsola.cpp
    cpp/src/dsp/phase_vocoder.cpp
    cpp/src/dsp/psola.cpp
    cpp/src/dsp/world.cpp
    cpp/src/dsp/resample.cpp
    cpp/src/dsp/loudness.cpp
    cpp/src/timeline/segment.cpp
    cpp/src/timeline/gap_map.cpp
    cpp/src/timeline/fitter.cpp
)

target_include_directories(autodub_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)
if(Eigen3_FOUND)
    target_link_libraries(autodub_core PUBLIC Eigen3::Eigen)
endif()
target_link_libraries(autodub_core PUBLIC
    PkgConfig::SNDFILE
    PkgConfig::FFTW3F
    Threads::Threads
)

# pybind11 Python extension module (optional: native DSP can be built without it)
set(PYBIND11_FINDPYTHON ON)
execute_process(
    COMMAND python3 -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
find_package(pybind11 QUIET)

if(pybind11_FOUND)
    pybind11_add_module(_autodub_cpp cpp/src/bindings.cpp)
    target_link_libraries(_autodub_cpp PRIVATE autodub_core)
    set_target_properties(_autodub_cpp PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/autodub"
    )
else()
    message(STATUS "pybind11 not found: skipping the Python extension target")
endif()

# Dependency-free native self-tests (no GoogleTest).
add_executable(autodub_dsp_selftest cpp/tests/test_elastic_selftest.cpp)
target_link_libraries(autodub_dsp_selftest PRIVATE autodub_core)
set_target_properties(autodub_dsp_selftest PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
)
add_executable(autodub_core_selftest cpp/tests/test_core_selftest.cpp)
target_link_libraries(autodub_core_selftest PRIVATE autodub_core)
set_target_properties(autodub_core_selftest PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
)
enable_testing()
add_test(NAME autodub_dsp_selftest COMMAND autodub_dsp_selftest)
add_test(NAME autodub_core_selftest COMMAND autodub_core_selftest)

# GoogleTest C++ unit tests
find_package(GTest QUIET)
if(GTest_FOUND)
    enable_testing()
    add_executable(autodub_cpp_tests cpp/tests/test_cpp_core.cpp)
    target_link_libraries(autodub_cpp_tests PRIVATE autodub_core GTest::gtest_main)
    set_target_properties(autodub_cpp_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    )
    add_test(NAME autodub_cpp_tests COMMAND autodub_cpp_tests)
endif()

# Google Benchmark C++ benchmarks
find_package(benchmark QUIET)
if(benchmark_FOUND)
    add_executable(autodub_cpp_bench cpp/benchmarks/bench_dsp.cpp)
    target_link_libraries(autodub_cpp_bench PRIVATE autodub_core benchmark::benchmark)
    set_target_properties(autodub_cpp_bench PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
    )
endif()
