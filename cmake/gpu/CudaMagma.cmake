openmx_gpu_setting(WITH_MAGMA auto)
openmx_gpu_setting(MAGMA_PREFIX "${_private}/magma-install")
openmx_gpu_setting(MAGMA_BUILD "${_gpu_build}/magma")
openmx_gpu_setting(MAGMA_JOBS 3)
openmx_gpu_setting(MAGMA_NODE_GPUS "${OPENMX_VISIBLE_GPU_COUNT}")
openmx_gpu_setting(MAGMA_HOST_CC "${GPUSOLVER2_HOST_CC}")
openmx_gpu_setting(MAGMA_HOST_CXX "${NVCC_HOST}")
openmx_gpu_setting(MAGMA_HOST_LIBDIR "")
openmx_gpu_setting(MAGMA_CPU_FLAGS "")
openmx_gpu_setting(MAGMA_CMAKE "${CMAKE_COMMAND}")
openmx_gpu_setting(MAGMA_LAPACK_LIBRARIES "${NVHPC_COMPILER_LIB}/liblapack_lp64.so;${NVHPC_COMPILER_LIB}/libblas_lp64.so")
if(NOT WITH_MAGMA MATCHES "^(0|1|auto)$")
  message(FATAL_ERROR "WITH_MAGMA must be auto, 1 or 0")
endif()
set(_magma_so "${MAGMA_PREFIX}/lib/libmagma.so")
if(WITH_MAGMA STREQUAL "1" OR
   (WITH_MAGMA STREQUAL "auto" AND MAGMA_NODE_GPUS GREATER 1 AND
    (MAGMA_PREFIX STREQUAL "${_private}/magma-install" OR NOT EXISTS "${_magma_so}")))
  set(_build_magma ON)
endif()
if(_build_magma OR (WITH_MAGMA STREQUAL "auto" AND EXISTS "${_magma_so}"))
  set(_have_magma ON)
  set(_magma_includes "${MAGMA_PREFIX}/include")
  add_library(openmx_magma SHARED IMPORTED)
  set_target_properties(openmx_magma PROPERTIES IMPORTED_LOCATION "${_magma_so}")
  message(STATUS "MAGMA: ${_magma_so}")
else()
  message(STATUS "MAGMA: disabled (WITH_MAGMA=${WITH_MAGMA})")
endif()

# A pre-installed library in auto mode is never cleaned or overwritten.
if(_have_magma AND NOT _build_magma)
  add_custom_target(magma-stack)
  return()
endif()
set(_magma_archs "${_cuda_images}")
list(LENGTH _sm _count)
if(_count EQUAL 1)
  set(_magma_archs "${_sm}")
endif()
set(_magma_env "MAGMA_BUILD=${MAGMA_BUILD}" "MAGMA_PREFIX=${MAGMA_PREFIX}"
  "MAGMA_ARCHIVE=${MAGMA_ARCHIVE}" "MAGMA_CUDA_HOME=${NVHPC_CUDA_HOME}"
  "MAGMA_MATH_DIR=${NVHPC_MATH_DIR}" "MAGMA_CPU_FLAGS=${MAGMA_CPU_FLAGS}"
  "MAGMA_CUDA_CPU_FLAGS=${NVCC_CPU_FLAGS}" "MAGMA_CC=${MAGMA_HOST_CC}" "MAGMA_CXX=${MAGMA_HOST_CXX}"
  "MAGMA_HOST_LIBDIR=${MAGMA_HOST_LIBDIR}" "MAGMA_CMAKE=${MAGMA_CMAKE}"
  "MAGMA_RUNTIME_DIRS=${NVHPC_COMPILER_LIB}")
set(_magma_signature "${CMAKE_CURRENT_BINARY_DIR}/magma-config.txt")
file(CONFIGURE OUTPUT "${_magma_signature}" CONTENT "@_magma_env@\n@_magma_archs@\n@MAGMA_LAPACK_LIBRARIES@\n" @ONLY)
set(_magma_stamp "${CMAKE_CURRENT_BINARY_DIR}/magma.done")
if(_build_magma)
  set(_magma_outputs BYPRODUCTS "${_magma_so}")
endif()
add_custom_command(OUTPUT "${_magma_stamp}" ${_magma_outputs}
  COMMAND ${_cuda_env} ${_magma_env} "MAGMA_JOBS=${MAGMA_JOBS}" "MAGMA_GPU_ARCH=${_magma_archs}"
    "MAGMA_LAPACK_LIBRARIES=${MAGMA_LAPACK_LIBRARIES}" sh "${_third}/build_magma.sh"
  COMMAND "${CMAKE_COMMAND}" -E touch "${_magma_stamp}"
  DEPENDS "${_magma_signature}" "${_third}/build_magma.sh" "${_third}/magma-device-map.patch"
    "${_third}/magma_device_map.h" ${MAGMA_ARCHIVE} VERBATIM)
add_custom_target(magma-stack DEPENDS "${_magma_stamp}")
if(_build_magma)
  add_dependencies(openmx_magma magma-stack)
endif()
