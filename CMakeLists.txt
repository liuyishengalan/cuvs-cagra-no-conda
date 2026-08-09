cmake_minimum_required(VERSION 3.27 FATAL_ERROR)
project(cuvs_cagra_no_conda LANGUAGES C)

find_package(CUDAToolkit REQUIRED)

set(CUVS_ROOT "${CMAKE_SOURCE_DIR}/.deps/cuvs" CACHE PATH "Extracted cuVS prefix")
find_library(CUVS_C_LIBRARY NAMES cuvs_c REQUIRED
             PATHS "${CUVS_ROOT}/lib" NO_DEFAULT_PATH)
find_library(NCCL_LIBRARY NAMES nccl REQUIRED
             HINTS "$ENV{EBROOTNCCL}/lib64" "$ENV{EBROOTNCCL}/lib")

set(CUDA_RUNTIME_TARGETS
  CUDA::cudart
  CUDA::cusolver
  CUDA::cublas
  CUDA::cublasLt
  CUDA::cusparse
  CUDA::curand
  CUDA::nvrtc
  CUDA::nvJitLink)

set(RUNTIME_RPATH "${CUVS_ROOT}/lib")
foreach(cuda_target IN LISTS CUDA_RUNTIME_TARGETS)
  if(NOT TARGET "${cuda_target}")
    message(FATAL_ERROR "Required CUDA library target is missing: ${cuda_target}")
  endif()
  get_target_property(cuda_library "${cuda_target}" IMPORTED_LOCATION)
  if(cuda_library)
    get_filename_component(cuda_library_dir "${cuda_library}" DIRECTORY)
    if(NOT cuda_library_dir MATCHES "(^|/)stubs/?$")
      list(APPEND RUNTIME_RPATH "${cuda_library_dir}")
    endif()
  endif()
endforeach()
get_filename_component(NCCL_LIBRARY_DIR "${NCCL_LIBRARY}" DIRECTORY)
list(APPEND RUNTIME_RPATH "${NCCL_LIBRARY_DIR}")
list(REMOVE_DUPLICATES RUNTIME_RPATH)

add_executable(cagra_test src/cagra_test.c)
target_compile_features(cagra_test PRIVATE c_std_11)
target_compile_options(cagra_test PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(cagra_test PRIVATE "${CUVS_ROOT}/include")
target_link_libraries(cagra_test PRIVATE
  "${CUVS_C_LIBRARY}"
  ${CUDA_RUNTIME_TARGETS}
  "${NCCL_LIBRARY}"
  m)
# DT_RPATH is inherited while resolving libcuvs_c.so's CUDA dependencies.
target_link_options(cagra_test PRIVATE "-Wl,--disable-new-dtags")
set_target_properties(cagra_test PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  INSTALL_RPATH "${RUNTIME_RPATH}"
  INSTALL_RPATH_USE_LINK_PATH FALSE)
