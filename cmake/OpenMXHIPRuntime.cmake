# Put ROCm's OpenMP ahead of the AOCC/Intel runtimes, including transitive
# dependencies. The application must work from a clean login shell.
# Both ROCm layouts must precede system paths: on some clusters the login
# node has llvm/lib while compute nodes expose only lib/llvm/lib. Loading
# system libomp with ROCm libomptarget can crash during device initialization.
set(_hip_runtime_dirs "${OPENMX_HIP_ROCM_ROOT}/llvm/lib"
                      "${OPENMX_HIP_ROCM_ROOT}/lib/llvm/lib"
                      "${OPENMX_HIP_ROCM_ROOT}/lib")
# MPI must precede host BLAS directories: a system OpenBLAS prefix may also
# contain a different OpenMPI with the same SONAME as the selected installation.
foreach(library IN LISTS MPI_C_LIBRARIES MPI_Fortran_LIBRARIES OPENMX_HIP_LINALG_LIBRARIES OPENMX_HIP_FFTW_LIBRARY)
  if(IS_ABSOLUTE "${library}")
    get_filename_component(directory "${library}" DIRECTORY)
    list(APPEND _hip_runtime_dirs "${directory}")
  endif()
endforeach()
list(APPEND _hip_runtime_dirs ${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES})
if(OPENMX_HIP_LINALG STREQUAL "AOCL" AND OPENMX_HIP_AOCC_LIB)
  list(APPEND _hip_runtime_dirs "${OPENMX_HIP_AOCC_LIB}")
endif()
list(REMOVE_DUPLICATES _hip_runtime_dirs)

# The ROCm OpenMP runtime must win over the AOCC or oneAPI runtime.
set(_hip_env "${CMAKE_COMMAND}" -E env "ROCM_PATH=${OPENMX_HIP_ROCM_ROOT}"
  "HIP_PATH=${OPENMX_HIP_ROCM_ROOT}" "LIBRARY_PATH=${OPENMX_HIP_ROCM_ROOT}/llvm/lib:$ENV{LIBRARY_PATH}")
