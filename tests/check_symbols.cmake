# Fails if the static library LIB needs a forbidden symbol from outside.
#   cmake -DLIB=<lib.a> -DNM=<nm> [-DNO_DOUBLE=ON] -P check_symbols.cmake
# Always forbidden: allocation and stdio. With NO_DOUBLE=ON (Cortex-M4 build)
# also any double arithmetic: the FPU there is single-precision, so double
# compiles to soft-float helpers (__aeabi_d*, int/float -> double) or to the
# double versions of libm functions.
execute_process(
    COMMAND "${NM}" -u "${LIB}"
    RESULT_VARIABLE status
    OUTPUT_VARIABLE symbols
    ERROR_VARIABLE diagnostics
)
if(NOT status STREQUAL "0")
    message(FATAL_ERROR "nm failed (${status}): ${diagnostics}")
endif()

set(denied "malloc|calloc|realloc|free|aligned_alloc|posix_memalign|printf|fprintf|sprintf|snprintf|vprintf|puts|putchar|fputs|fwrite|fopen|fclose|exit|abort|__assert_fail|__assert_rtn")
if(NO_DOUBLE)
    string(APPEND denied "|__aeabi_d[a-z0-9]+|__aeabi_(f|i|ui|l|ul)2d")
    string(APPEND denied "|tanh|exp|log|sqrt|pow|sin|cos|fabs|floor|ceil|fmod")
endif()

string(REPLACE "\n" ";" lines "${symbols}")
foreach(line IN LISTS lines)
    # nm -u emits just the name on macOS, but prefixes it with U on GNU nm.
    string(STRIP "${line}" line)
    if(line MATCHES "^(U[ \t]+)?(_?(${denied}))$")
        list(APPEND offending "${CMAKE_MATCH_2}")
    endif()
endforeach()

if(offending)
    list(REMOVE_DUPLICATES offending)
    list(JOIN offending ", " names)
    message(FATAL_ERROR "Forbidden undefined symbols in ${LIB}: ${names}")
endif()
