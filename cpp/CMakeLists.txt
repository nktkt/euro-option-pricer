cmake_minimum_required(VERSION 3.20)
project(euro_pricer VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Release build optimizations
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -fsanitize=address,undefined -fno-omit-frame-pointer")

# Core library
add_library(pricer_lib
    src/black_scholes.cpp
    src/numerical.cpp
    src/market_data.cpp
)
target_include_directories(pricer_lib PUBLIC include)

# Main executable
add_executable(pricer src/main.cpp)
target_link_libraries(pricer PRIVATE pricer_lib)

# Tests (Google Test via FetchContent)
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(pricer_tests tests/test_pricer.cpp)
target_link_libraries(pricer_tests PRIVATE pricer_lib GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(pricer_tests)

# Benchmark
FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.8.3
)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(benchmark)

add_executable(pricer_bench bench/bench_pricer.cpp)
target_link_libraries(pricer_bench PRIVATE pricer_lib benchmark::benchmark)
