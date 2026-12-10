# Tests also see core/src, so they can call internal lrt__ functions.
foreach(test_name test_model test_kernels)
    add_executable(${test_name} core/${test_name}.c)
    target_include_directories(${test_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/core/src")
    target_compile_options(${test_name} PRIVATE ${lrt_c_options})
    target_link_libraries(${test_name} PRIVATE latentrt_core m)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

add_test(NAME core_symbol_guard
    COMMAND "${CMAKE_COMMAND}" "-DLIB=$<TARGET_FILE:latentrt_core>" "-DNM=${CMAKE_NM}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.cmake"
)
