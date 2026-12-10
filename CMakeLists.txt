cmake_minimum_required(VERSION 3.20)
project(LatentRT LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(lrt_c_options
    -Wall -Wextra -Wpedantic -Wdouble-promotion -Wshadow
    -Wstrict-prototypes -Wcast-qual -ffp-contract=off
)

option(LRT_BUILD_TESTS "Build the tests (off for bare-metal cross builds)" ON)

add_subdirectory(core)
if(LRT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
