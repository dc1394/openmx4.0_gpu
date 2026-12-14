# Use the same installation as the GPU probes even if PATH still points
# to an earlier SDK. Do not cache automatic selections across SDK upgrades.
set(_defaults "${CMAKE_CURRENT_LIST_DIR}/cuda-defaults.conf")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_defaults}")
file(STRINGS "${_defaults}" _cuda_defaults REGEX "^OPENMX_DEFAULT_")
foreach(_line IN LISTS _cuda_defaults)
  if(_line MATCHES "^([A-Z_]+)=(.+)$")
    set(${CMAKE_MATCH_1} "${CMAKE_MATCH_2}")
  endif()
endforeach()

openmx_gpu_setting(NVHPC_ROOT "${OPENMX_DEFAULT_NVHPC_ROOT}")
openmx_gpu_setting(NVHPC_CUDA_VERSION "${OPENMX_DEFAULT_CUDA_VERSION}")
set(_cuda_home "/usr/local/cuda-${NVHPC_CUDA_VERSION}")
if(NOT EXISTS "${_cuda_home}/include/cuda.h")
  set(_cuda_home "${NVHPC_ROOT}/cuda/${NVHPC_CUDA_VERSION}")
endif()
openmx_gpu_setting(NVHPC_CUDA_HOME "${_cuda_home}")
openmx_gpu_setting(NVHPC_MPI_BIN "${NVHPC_ROOT}/comm_libs/mpi/bin")
openmx_gpu_setting(NVHPC_COMPILER_BIN "${NVHPC_ROOT}/compilers/bin")

# An external NVHPC_CUDA_HOME disables automatic selection in the HPC-X
# wrappers. Use the SDK's communication libraries in builds and CTest alike.
set(_comm_home "${NVHPC_ROOT}/comm_libs/${NVHPC_CUDA_VERSION}")
if(NOT IS_DIRECTORY "${_comm_home}")
  file(GLOB _hpcx "${NVHPC_ROOT}/comm_libs/*/hpcx")
  set(_comm_home "")
  if(_hpcx)
    list(GET _hpcx -1 _last_hpcx)
    get_filename_component(_comm_home "${_last_hpcx}" DIRECTORY)
  endif()
endif()
openmx_gpu_setting(NVHPC_COMM_HOME "${_comm_home}")
set(_cuda_mpi_search HINTS "${NVHPC_MPI_BIN}" NO_CACHE)
set(_cuda_mpi_environment
  "PATH=path_list_prepend:${NVHPC_COMPILER_BIN}"
  "PATH=path_list_prepend:${NVHPC_MPI_BIN}")
if(NVHPC_COMM_HOME)
  list(APPEND _cuda_mpi_environment "NVCOMPILER_COMM_LIBS_HOME=set:${NVHPC_COMM_HOME}")
endif()

message(STATUS "NVIDIA HPC SDK: ${NVHPC_ROOT} (MPI: ${NVHPC_MPI_BIN})")
set(_cuda_version_file "${NVHPC_CUDA_HOME}/version.json")
if(EXISTS "${_cuda_version_file}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_cuda_version_file}")
  file(READ "${_cuda_version_file}" _cuda_json)
  string(JSON _version ERROR_VARIABLE _error GET "${_cuda_json}" cuda version)
  if(NOT _error)
    set(_cuda_release " ${_version}")
  endif()
endif()
message(STATUS "CUDA toolkit${_cuda_release}: ${NVHPC_CUDA_HOME}")

# When the optional Kokkos CUDA core enables the CUDA language, select the
# same nvcc as the native adapters unless the user supplied a compiler.
if(NOT CMAKE_CUDA_COMPILER
   AND NOT DEFINED ENV{CUDACXX} AND EXISTS "${NVHPC_CUDA_HOME}/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "${NVHPC_CUDA_HOME}/bin/nvcc" CACHE FILEPATH "CUDA compiler")
endif()

openmx_gpu_setting(NVHPC_CUDA_TARGET "${NVHPC_CUDA_HOME}/targets/x86_64-linux")
openmx_gpu_setting(NVHPC_COMPILER_LIB "${NVHPC_ROOT}/compilers/lib")
set(_math "${NVHPC_CUDA_TARGET}")
if(NOT EXISTS "${_math}/include/cusolverDn.h")
  set(_math "${NVHPC_ROOT}/math_libs/${NVHPC_CUDA_VERSION}/targets/x86_64-linux")
endif()
openmx_gpu_setting(NVHPC_MATH_DIR "${_math}")
openmx_gpu_setting(MPICC "${NVHPC_MPI_BIN}/mpicc")
openmx_gpu_setting(MPIF90 "${NVHPC_MPI_BIN}/mpif90")
openmx_gpu_setting(NVCC_HOST "${NVHPC_COMPILER_BIN}/nvc++")
