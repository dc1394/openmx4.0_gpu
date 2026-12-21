include("${CMAKE_CURRENT_LIST_DIR}/../OpenMXSolverArchives.cmake")
openmx_gpu_setting(GPUSOLVER2_PREFIX "${_private}/gpusolver2-install")
openmx_gpu_setting(GPUSOLVER2_BUILD "${_gpu_build}/gpusolver2")
openmx_gpu_setting(GPUSOLVER2_DIST "${_third}/dist")
openmx_gpu_setting(GPUSOLVER2_JOBS "${OPENMX_BUILD_JOBS}")
openmx_gpu_setting(GPUSOLVER2_CMAKE "${CMAKE_COMMAND}")
openmx_gpu_setting(GPUSOLVER2_ELPA_VER "2026.02.002")
openmx_gpu_setting(GPUSOLVER2_TOOL_PATH "")
openmx_gpu_setting(GPUSOLVER2_HOST_LIBDIR "")
set(_elpa_include "${GPUSOLVER2_PREFIX}/include/elpa_openmp-${GPUSOLVER2_ELPA_VER}")
openmx_solver_archives("${GPUSOLVER2_PREFIX}" _solver_link)
set(_solver_files ${_solver_link})
list(FILTER _solver_files INCLUDE REGEX "[.]a$")
set(GPUSOLVER2_ELPA_PATCH "${_third}/patch_elpa_band_step.py")
set(_solver_dependencies "${GPUSOLVER2_ELPA_PATCH}")
set(_solver_env "${CMAKE_COMMAND}" -E env)
if(_backend STREQUAL "CUDA")
  set(_solver_env ${_cuda_env})
  set(_script "${_third}/build_gpusolver2_stack.sh")
  list(APPEND _solver_dependencies "${_third}/tiledmm-openmx-gemm-hook.patch")
  openmx_gpu_setting(GPUSOLVER2_HOST_CC gcc)
  openmx_gpu_setting(GPUSOLVER2_HOST_CXX g++)
  openmx_gpu_setting(GPUSOLVER2_SCALAPACK_SO "${NVHPC_MPI_LIBDIR}/libscalapack_lp64.so")
  openmx_gpu_setting(GPUSOLVER2_MPI_BIN "${NVHPC_MPI_BIN}")
  openmx_gpu_setting(GPUSOLVER2_MPI_LIBDIR "${NVHPC_MPI_LIBDIR}")
  openmx_gpu_setting(GPUSOLVER2_ELPA_KERNELS auto)
  openmx_gpu_setting(GPUSOLVER2_ELPA_FCFLAGS "")
  openmx_gpu_setting(GPUSOLVER2_NVCC "${CMAKE_CUDA_COMPILER}")
  openmx_mpi_query(_solver_mpi_includes "${GPUSOLVER2_MPI_BIN}/mpicc" incdirs)
  set(_solver_arch "${_sm}")
  list(APPEND _solver_env
    "GPUSOLVER2_NVCC=${GPUSOLVER2_NVCC}" "GPUSOLVER2_CUDA_HOME=${NVHPC_CUDA_HOME}"
    "GPUSOLVER2_MATH_DIR=${NVHPC_MATH_DIR}" "GPUSOLVER2_COMPILER_LIB=${NVHPC_COMPILER_LIB}"
    "GPUSOLVER2_COMPILER_BIN=${NVHPC_COMPILER_BIN}" "GPUSOLVER2_HOST_LIBDIR=${GPUSOLVER2_HOST_LIBDIR}"
    "GPUSOLVER2_ELPA_KERNELS=${GPUSOLVER2_ELPA_KERNELS}" "GPUSOLVER2_ELPA_FCFLAGS=${GPUSOLVER2_ELPA_FCFLAGS}")
  if(OPENMX_BUILD_HOST_AUTOTOOLS)
    set(_tools "${_gpu_build}/host-tools")
    add_custom_command(OUTPUT "${_tools}/.libtool-2.4.7.done"
      COMMAND sh "${_third}/build_host_autotools.sh" "${_tools}" "${GPUSOLVER2_JOBS}"
      DEPENDS "${_third}/build_host_autotools.sh" VERBATIM)
    list(APPEND _solver_dependencies "${_tools}/.libtool-2.4.7.done")
    set(GPUSOLVER2_TOOL_PATH "${_tools}/bin")
  endif()
else()
  set(_script "${_hip_deps}/build_gpusolver2_stack.sh")
  set(GPUSOLVER2_HOST_CC "${CMAKE_C_COMPILER}")
  set(GPUSOLVER2_HOST_CXX "${CMAKE_CXX_COMPILER}")
  set(GPUSOLVER2_MPI_BIN "${_hip_mpi_bin}")
  list(GET MPI_C_LIBRARIES 0 _mpi_lib)
  get_filename_component(GPUSOLVER2_MPI_LIBDIR "${_mpi_lib}" DIRECTORY)
  set(_solver_arch "${OPENMX_GPU_ARCH}")
  list(APPEND _solver_dependencies "${_hip_stack_config}")
  if(TARGET openmx_hip_scalapack_build)
    list(APPEND _solver_dependencies openmx_hip_scalapack_build)
  endif()
  list(APPEND _solver_env
    "GPUSOLVER2_ROCM=${OPENMX_HIP_ROCM_ROOT}" "GPUSOLVER2_HIPCC=${OPENMX_HIP_ROCM_ROOT}/bin/hipcc"
    "GPUSOLVER2_HOST_CONFIG=${_hip_stack_config}" "GPUSOLVER2_AOCL_THREADING=${OPENMX_HIP_AOCL_THREADING}")
endif()
foreach(key DIST BUILD PREFIX CMAKE MPI_BIN MPI_LIBDIR HOST_CC HOST_CXX SCALAPACK_SO ELPA_VER ELPA_PATCH TOOL_PATH)
  list(APPEND _solver_env "GPUSOLVER2_${key}=${GPUSOLVER2_${key}}")
endforeach()
# The configuration file changes only when a build input changes. This works
# with Unix Makefiles as well as Ninja, even when command lines change.
set(_signature "${CMAKE_CURRENT_BINARY_DIR}/solver-config.txt")
file(CONFIGURE OUTPUT "${_signature}" CONTENT "@_solver_env@\n@_solver_arch@\n" @ONLY)
file(GLOB _solver_inputs CONFIGURE_DEPENDS "${GPUSOLVER2_DIST}/*.zip")
set(_solver_done "${CMAKE_CURRENT_BINARY_DIR}/solver.done")
add_custom_command(OUTPUT "${_solver_done}" BYPRODUCTS ${_solver_files}
  COMMAND ${_solver_env} "GPUSOLVER2_GPU_ARCH=${_solver_arch}" "GPUSOLVER2_JOBS=${GPUSOLVER2_JOBS}" sh "${_script}"
  COMMAND "${CMAKE_COMMAND}" -E touch "${_solver_done}"
  DEPENDS "${_signature}" "${_script}" ${_solver_dependencies} ${_solver_inputs}
  COMMENT "Building the ${_backend} ELPA and COSMA stack" VERBATIM)
add_custom_target(gpusolver2-stack DEPENDS "${_solver_done}")
