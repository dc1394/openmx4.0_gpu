# Select one consistent set of CUDA headers, libraries and compiler tools.
# Keep SDK-specific variables local to vendor targets and dependency builds.
set(_cuda_env "${CMAKE_COMMAND}" -E env)
foreach(var CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH LD_LIBRARY_PATH
    CC CXX CPP CFLAGS CXXFLAGS CPPFLAGS FCFLAGS FFLAGS LDFLAGS LIBS
    GCC GXX LD AS AR NM RANLIB OBJDUMP STRIP READELF ADDR2LINE DLLTOOL
    BUILD HOST build_alias host_alias NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS)
  list(APPEND _cuda_env "--unset=${var}")
endforeach()
list(APPEND _cuda_env
  "PATH=${NVHPC_CUDA_HOME}/bin:${NVHPC_COMPILER_BIN}:${NVHPC_MPI_BIN}:/usr/local/bin:/usr/bin:/bin"
  "NVHPC_CUDA_HOME=${NVHPC_CUDA_HOME}" "NVCOMPILER_CUDA_HOME=${NVHPC_CUDA_HOME}"
  "CUDA_HOME=${NVHPC_CUDA_HOME}" "NVCOMPILER_MATH_LIBS_HOME=${NVHPC_MATH_DIR}"
  "NVCOMPILER_COMM_LIBS_HOME=${NVHPC_COMM_HOME}")

function(openmx_mpi_query result wrapper what)
  execute_process(COMMAND ${_cuda_env} "${wrapper}" --showme:${what}
    OUTPUT_VARIABLE flags OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  separate_arguments(flags UNIX_COMMAND "${flags}")
  set(${result} "${flags}" PARENT_SCOPE)
endfunction()
openmx_mpi_query(_mpi_c "${MPICC}" compile)
openmx_mpi_query(_mpi_dirs "${MPICC}" libdirs)
list(GET _mpi_dirs 0 _mpi_lib)
openmx_gpu_setting(NVHPC_MPI_LIBDIR "${_mpi_lib}")
openmx_gpu_setting(NVPL_SCALAPACK_LIB "${NVHPC_MPI_LIBDIR}/libscalapack_lp64.a")
openmx_gpu_setting(NVPL_LAPACK_LIB "${NVHPC_COMPILER_LIB}/liblapack_lp64.a")
openmx_gpu_setting(NVPL_BLAS_LIB "${NVHPC_COMPILER_LIB}/libblas_lp64.a")
openmx_gpu_setting(CUOBJDUMP "${NVHPC_CUDA_HOME}/bin/cuobjdump")
openmx_gpu_setting(NVCC_CPU_FLAGS "")
separate_arguments(_nvcc_cpu UNIX_COMMAND "${NVCC_CPU_FLAGS}")
if(OPENMX_CUDA_ARCHITECTURES)
  set(_sm ${OPENMX_CUDA_ARCHITECTURES})
else()
  set(_sm "${OPENMX_CUDA_ARCH}")
endif()
list(JOIN _sm ",cc" _sm_flags)
set(_acc_flags -acc "-gpu=cc${_sm_flags}")
set(_cuda_images ${_sm})
list(TRANSFORM _cuda_images APPEND "-real")
set(_cuda_includes "${NVHPC_MATH_DIR}/include" "${NVHPC_CUDA_TARGET}/include" "${NVHPC_CUDA_HOME}/include")
execute_process(COMMAND ${_cuda_env} "${NVHPC_COMPILER_BIN}/nvc" --version
  OUTPUT_VARIABLE _nvc_version COMMAND_ERROR_IS_FATAL ANY)
if(_nvc_version MATCHES "nvc 26[.]5-")
  # nvc 26.5 cannot lower explicit OpenACC fmaf calls in double-float code.
  set(_fma_workaround -Mnobuiltin)
endif()
message(STATUS "OpenACC targets: ${_sm_flags} / MPI libraries: ${NVHPC_MPI_LIBDIR}")
