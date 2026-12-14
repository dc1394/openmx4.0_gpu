# Use the same installation as source/Makefile even if PATH still points
# to an earlier SDK. Do not cache automatic selections across SDK upgrades.
set(_defaults "${CMAKE_CURRENT_LIST_DIR}/../source/openmx_cuda_defaults.mk")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_defaults}")
file(STRINGS "${_defaults}" _cuda_defaults REGEX "^OPENMX_DEFAULT_")
foreach(_line IN LISTS _cuda_defaults)
  if(_line MATCHES "^([A-Z_]+)=(.+)$")
    set(${CMAKE_MATCH_1} "${CMAKE_MATCH_2}")
  endif()
endforeach()

# Resolve each setting once at configure time, including overrides passed
# through the existing OPENMX_MAKE_OPTIONS interface.
function(_openmx_cuda_setting key fallback)
  set(value "${fallback}")
  if(DEFINED ${key})
    set(value "${${key}}")
  elseif(DEFINED ENV{${key}})
    set(value "$ENV{${key}}")
  endif()
  foreach(_option IN LISTS OPENMX_MAKE_OPTIONS)
    if(_option MATCHES "^${key}=(.*)$")
      if(DEFINED ${key} AND NOT "${value}" STREQUAL "${CMAKE_MATCH_1}")
        message(FATAL_ERROR "${key} in OPENMX_MAKE_OPTIONS conflicts with -D${key}")
      endif()
      set(${key} "${CMAKE_MATCH_1}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
  set(${key} "${value}" PARENT_SCOPE)
  list(APPEND _cuda_make_options "${key}=${value}")
  set(_cuda_make_options "${_cuda_make_options}" PARENT_SCOPE)
endfunction()

set(_cuda_make_options)
_openmx_cuda_setting(NVHPC_ROOT "${OPENMX_DEFAULT_NVHPC_ROOT}")
_openmx_cuda_setting(NVHPC_CUDA_VERSION "${OPENMX_DEFAULT_CUDA_VERSION}")
set(_cuda_home "/usr/local/cuda-${NVHPC_CUDA_VERSION}")
if(NOT EXISTS "${_cuda_home}/include/cuda.h")
  set(_cuda_home "${NVHPC_ROOT}/cuda/${NVHPC_CUDA_VERSION}")
endif()
_openmx_cuda_setting(NVHPC_CUDA_HOME "${_cuda_home}")
_openmx_cuda_setting(NVHPC_MPI_BIN "${NVHPC_ROOT}/comm_libs/mpi/bin")
_openmx_cuda_setting(NVHPC_COMPILER_BIN "${NVHPC_ROOT}/compilers/bin")

# An external NVHPC_CUDA_HOME disables automatic selection in the HPC-X
# wrappers. Use the SDK's communication libraries in make and CTest alike.
set(_comm_home "${NVHPC_ROOT}/comm_libs/${NVHPC_CUDA_VERSION}")
if(NOT IS_DIRECTORY "${_comm_home}")
  file(GLOB _hpcx "${NVHPC_ROOT}/comm_libs/*/hpcx")
  set(_comm_home "")
  if(_hpcx)
    list(GET _hpcx -1 _last_hpcx)
    get_filename_component(_comm_home "${_last_hpcx}" DIRECTORY)
  endif()
endif()
_openmx_cuda_setting(NVHPC_COMM_HOME "${_comm_home}")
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
string(TOUPPER "${OPENMX_CORE_BACKEND}" _cuda_core_backend)
if(_cuda_core_backend STREQUAL "CUDA" AND NOT CMAKE_CUDA_COMPILER
   AND NOT DEFINED ENV{CUDACXX} AND EXISTS "${NVHPC_CUDA_HOME}/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "${NVHPC_CUDA_HOME}/bin/nvcc" CACHE FILEPATH "CUDA compiler")
endif()
