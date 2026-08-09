cmake_minimum_required(VERSION 3.27 FATAL_ERROR)
project(cuvs_cagra_no_conda LANGUAGES C)

find_package(CUDAToolkit REQUIRED)

set(CUVS_ROOT "${CMAKE_SOURCE_DIR}/.deps/cuvs" CACHE PATH "Extracted cuVS prefix")
find_library(CUVS_C_LIBRARY NAMES cuvs_c REQUIRED
             PATHS "${CUVS_ROOT}/lib" NO_DEFAULT_PATH)

add_executable(cagra_test src/cagra_test.c)
target_compile_features(cagra_test PRIVATE c_std_11)
target_compile_options(cagra_test PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(cagra_test PRIVATE "${CUVS_ROOT}/include")
target_link_libraries(cagra_test PRIVATE "${CUVS_C_LIBRARY}" CUDA::cudart m)
# DT_RPATH is inherited while resolving libcuvs_c.so's CUDA dependencies.
target_link_options(cagra_test PRIVATE "-Wl,--disable-new-dtags")
set_target_properties(cagra_test PROPERTIES
  BUILD_RPATH "${CUVS_ROOT}/lib;${CUDAToolkit_LIBRARY_DIR}")
