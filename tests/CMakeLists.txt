add_executable(test_model core/test_model.c)
target_include_directories(test_model PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_model PRIVATE ${lrt_warning_options})
target_link_libraries(test_model PRIVATE latentrt_core m)
add_test(NAME test_model COMMAND test_model)

add_test(NAME core_no_alloc_guard
    COMMAND "${CMAKE_COMMAND}" "-DLIB=$<TARGET_FILE:latentrt_core>" "-DNM=${CMAKE_NM}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_no_alloc.cmake"
)
