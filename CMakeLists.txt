cmake_minimum_required(VERSION 3.20)
project(LatentRT LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(lrt_warning_options
    -Wall -Wextra -Wpedantic -Wdouble-promotion -Wshadow
    -Wstrict-prototypes -Wcast-qual -ffp-contract=off
)

enable_testing()
add_subdirectory(core)
add_subdirectory(tests)
