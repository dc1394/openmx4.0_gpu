# Use a C linker driver for both offload models. Keep static dependency
# groups ordered, in particular ELPA/COSMA before vendor ScaLAPACK.
add_library(openmx_gpu_runtime INTERFACE)
add_dependencies(openmx_gpu_runtime openmx_gpu_libraries)
if(_backend STREQUAL "CUDA")
  set(_sdk_paths "${NVHPC_MPI_LIBDIR}" "${NVHPC_CUDA_TARGET}/lib" "${NVHPC_MATH_DIR}/lib"
    "${NVHPC_COMPILER_LIB}")
  if(GPUSOLVER2_HOST_LIBDIR)
    list(APPEND _sdk_paths "${GPUSOLVER2_HOST_LIBDIR}")
  endif()
  target_link_directories(openmx_gpu_runtime INTERFACE ${_sdk_paths})
  target_link_options(openmx_gpu_runtime INTERFACE "-L${NVHPC_CUDA_TARGET}/lib/stubs" ${_acc_flags} -fopenmp -mp -pgf90libs -Wl,--disable-new-dtags)
  target_link_libraries(openmx_gpu_runtime INTERFACE openmx_gemmul8 "${_fftw_lib}" ${_solver_link})
  if(_have_magma)
    list(APPEND _sdk_paths "${MAGMA_PREFIX}/lib")
    target_link_libraries(openmx_gpu_runtime INTERFACE openmx_magma)
  endif()
  target_link_libraries(openmx_gpu_runtime INTERFACE
    "$<LINK_GROUP:RESCAN,${NVPL_SCALAPACK_LIB},${NVPL_LAPACK_LIB},${NVPL_BLAS_LIB}>"
    mpi_usempif08 mpi_usempi_ignore_tkr mpi_mpifh mpi
    -Wl,--no-as-needed nvJitLink cusparse -Wl,--as-needed cudart cusolver cublas cublasLt
    -cuda cuda nvidia-ml stdc++ atomic)
else()
  set(_sdk_paths ${_hip_runtime_dirs})
  separate_arguments(_fortran_link UNIX_COMMAND "${_hip_fortran_link}")
  separate_arguments(_mpi_link UNIX_COMMAND "${_hip_mpi_link}")
  target_link_directories(openmx_gpu_runtime INTERFACE ${_sdk_paths})
  target_link_options(openmx_gpu_runtime INTERFACE -fopenmp ${_accelerator})
  target_link_libraries(openmx_gpu_runtime INTERFACE openmx_magma openmx_gemmul8
    "${OPENMX_HIP_FFTW_LIBRARY}" m ${_solver_link} ${_hip_complete_math} ${_mpi_link}
    amd_smi hipsolver rocsolver hipblas hipblaslt rocblas hipsparse amdhip64
    ${_fortran_link} stdc++ -Wl,--disable-new-dtags)
endif()
target_link_libraries(openmx_gpu_runtime INTERFACE pthread dl openmx_core m)
include(Program.cmake)

add_library(openmx_main OBJECT "${_native}/openmx.c")
target_link_libraries(openmx_main PRIVATE openmx_compilation)
target_compile_options(openmx_main PRIVATE ${_accelerator} ${_warnings} -O3)
if(_backend STREQUAL "CUDA")
  include(CudaStack.cmake)
endif()

add_executable(openmx_gpu_application $<TARGET_OBJECTS:openmx_main> ${_object_files})
set_target_properties(openmx_gpu_application PROPERTIES OUTPUT_NAME openmx
  RUNTIME_OUTPUT_DIRECTORY "${_native}")
openmx_link_program(openmx_gpu_application)
if(BUILD_TESTING)
  add_executable(openmx_nc_chain EXCLUDE_FROM_ALL "${_native}/openmx.c" ${_object_files})
  target_compile_definitions(openmx_nc_chain PRIVATE OPENMX_TEST_NC_CHAIN=1)
  target_link_libraries(openmx_nc_chain PRIVATE openmx_compilation)
  target_compile_options(openmx_nc_chain PRIVATE ${_accelerator} ${_warnings} -O3)
  set_target_properties(openmx_nc_chain PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  openmx_link_program(openmx_nc_chain)
endif()
if(_backend STREQUAL "CUDA")
  # nvc puts --enable-new-dtags after user flags. DT_RPATH is essential to
  # prevent LD_LIBRARY_PATH from loading an incompatible CUDA library.
  set_property(TARGET openmx_gpu_application APPEND PROPERTY LINK_DEPENDS "$<TARGET_FILE:force_rpath>")
  add_custom_command(TARGET openmx_gpu_application POST_BUILD
    COMMAND "$<TARGET_FILE:force_rpath>" "$<TARGET_FILE:openmx_gpu_application>" VERBATIM)
endif()

if(OPENMX_BUILD_API)
  add_library(openmx_api STATIC "${_native}/openmx_api.c" ${_object_files})
  set_target_properties(openmx_api PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  target_compile_options(openmx_api PRIVATE ${_accelerator} ${_warnings} -O3)
  target_link_libraries(openmx_api PRIVATE openmx_compilation PUBLIC openmx_gpu_runtime)
  target_include_directories(openmx_api PUBLIC "${_native}")
  # The public C header exposes MPI_Comm, including to callers that do
  # not compile their own sources with an MPI compiler wrapper.
  target_compile_options(openmx_api INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:${_mpi_c}>")
  include(FortranAPI.cmake)
  if(BUILD_TESTING)
    add_executable(openmx_api_smoke "${CMAKE_SOURCE_DIR}/tests/test_external_api.c")
    target_link_libraries(openmx_api_smoke PRIVATE openmx_api)
    add_executable(openmx_host_overlap_mpi "${CMAKE_SOURCE_DIR}/tests/host_overlap_mpi.c")
    target_link_libraries(openmx_host_overlap_mpi PRIVATE openmx_api openmx_compilation)
    add_executable(openmx_autopath_mpi "${CMAKE_SOURCE_DIR}/tests/scf_autopath_mpi.c")
    target_link_libraries(openmx_autopath_mpi PRIVATE openmx_api openmx_compilation)
    set_target_properties(openmx_api_smoke openmx_host_overlap_mpi openmx_autopath_mpi
      PROPERTIES LINKER_LANGUAGE C CUDA_RUNTIME_LIBRARY None)
    if(_backend STREQUAL "CUDA")
      find_program(_api_mpiexec NAMES mpirun mpiexec ${_cuda_mpi_search})
    else()
      set(_api_mpiexec "${MPIEXEC_EXECUTABLE}")
    endif()
    if(_api_mpiexec)
      add_test(NAME gpu-api-mpi COMMAND "${_api_mpiexec}" -np 2 "$<TARGET_FILE:openmx_api_smoke>")
      add_test(NAME gpu-api-host-overlap COMMAND "${_api_mpiexec}" -np 2 "$<TARGET_FILE:openmx_host_overlap_mpi>")
      add_test(NAME gpu-scf-autopath-mpi COMMAND "${_api_mpiexec}" -np 2 "$<TARGET_FILE:openmx_autopath_mpi>")
      set_tests_properties(gpu-scf-autopath-mpi PROPERTIES LABELS "integration;gpu;mpi;scf"
        PROCESSORS 2 TIMEOUT 60 ENVIRONMENT "OPENMX_GPU=0;OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")
      set_tests_properties(gpu-api-mpi gpu-api-host-overlap PROPERTIES LABELS "integration;gpu;mpi"
        PROCESSORS 2 TIMEOUT 120 ENVIRONMENT "OPENMX_GPU=0;OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")
      if(_backend STREQUAL "CUDA")
        set_property(TEST gpu-api-mpi gpu-api-host-overlap gpu-scf-autopath-mpi APPEND PROPERTY ENVIRONMENT_MODIFICATION ${_cuda_mpi_environment})
      endif()
    endif()
  endif()
endif()
