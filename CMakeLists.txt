cmake_minimum_required(VERSION 3.30.4 FATAL_ERROR)
project(cuvs_cagra_no_conda LANGUAGES C)

find_package(CUDAToolkit REQUIRED)

set(CUVS_ROOT "${CMAKE_SOURCE_DIR}/.deps/cuvs" CACHE PATH "Extracted cuVS prefix")
find_package(cuvs 26.06 CONFIG REQUIRED COMPONENTS c_api
             PATHS "${CUVS_ROOT}" NO_DEFAULT_PATH)

add_executable(cagra_test src/cagra_test.c)
target_compile_features(cagra_test PRIVATE c_std_11)
target_compile_options(cagra_test PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(cagra_test PRIVATE "${CUVS_ROOT}/include")
target_link_libraries(cagra_test PRIVATE cuvs::c_api CUDA::cudart m)
set_target_properties(cagra_test PROPERTIES
  BUILD_RPATH "${CUVS_ROOT}/lib;${CUDAToolkit_LIBRARY_DIR}")
