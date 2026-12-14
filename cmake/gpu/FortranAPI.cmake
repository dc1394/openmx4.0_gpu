# Probe the MPI module separately from the real wrapper. Errors in the
# wrapper must never silently switch the ABI.
set(_binding openmx_api_f08.f90)
if(_backend STREQUAL "HIP")
  include(CheckFortranSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_LIBRARIES MPI::MPI_Fortran)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  check_fortran_source_compiles("program probe
    use mpi_f08, only: MPI_Comm
    type(MPI_Comm) :: comm
    end program" OPENMX_HIP_MPI_F08 SRC_EXT F90)
  unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
  cmake_pop_check_state()
  if(NOT OPENMX_HIP_MPI_F08)
    message(STATUS "HIP Fortran API: mpi_f08 unavailable, using integer MPI communicators")
    set(_binding openmx_api_mpi.f90)
  endif()
  separate_arguments(_mpi_fc UNIX_COMMAND "${_hip_Fortran_flags}")
else()
  if(NOT CMAKE_Fortran_COMPILER)
    set(CMAKE_Fortran_COMPILER "${NVHPC_COMPILER_BIN}/nvfortran")
  endif()
  enable_language(Fortran)
  openmx_mpi_query(_mpi_fc "${MPIF90}" compile)
endif()
add_library(openmx_api_f08 STATIC "${_native}/${_binding}")
set_target_properties(openmx_api_f08 PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  Fortran_MODULE_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_options(openmx_api_f08 PRIVATE ${_mpi_fc} -O2 -fopenmp)
target_include_directories(openmx_api_f08 INTERFACE "${CMAKE_BINARY_DIR}")
target_link_libraries(openmx_api_f08 INTERFACE openmx_api)
add_dependencies(openmx_api_f08 openmx_api)
