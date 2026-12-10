add_library(latentrt_core STATIC src/lrt_model.c src/lrt_kernels.c)
target_include_directories(latentrt_core PUBLIC include)
target_compile_options(latentrt_core PRIVATE -std=c11 ${lrt_c_options} -Werror)
