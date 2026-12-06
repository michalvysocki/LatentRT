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
