# Optional probes use the application's exact MPI, device and math libraries.
# They have no launch step and never replace the installed executable.
foreach(probe openmx_check_elpa openmx_check_elpa_workers)
  add_executable(${probe} EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/tests/elpa_cpu_mpi.c"
    "${_native}/openmx_elpa_cpu.c" "${_native}/openmx_env.c")
  target_include_directories(${probe} PRIVATE "${_elpa_include}")
  target_link_libraries(${probe} PRIVATE openmx_compilation)
  target_compile_options(${probe} PRIVATE -O3)
  openmx_link_program(${probe})
  set_target_properties(${probe} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/diagnostics")
endforeach()
target_compile_definitions(openmx_check_elpa_workers PRIVATE OPENMX_TEST_ELPA_WORKERS)
target_link_options(openmx_check_elpa_workers PRIVATE -Wl,--wrap=omp_get_thread_num)

# Link production objects on demand. Probes that need private entry points
# can include their solver translation unit without duplicate definitions.
add_library(openmx_diagnostic_objects STATIC EXCLUDE_FROM_ALL ${_object_files})
function(openmx_solver_probe name directory)
  add_executable(${name} EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/${directory}/${name}.c")
  target_compile_options(${name} PRIVATE ${_accelerator} -O3)
  target_link_libraries(${name} PRIVATE openmx_compilation openmx_diagnostic_objects)
  openmx_link_program(${name})
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/diagnostics")
endfunction()
openmx_solver_probe(bench_dclno_solver tools)
openmx_solver_probe(check_eigen_refine tests)
if(_backend STREQUAL "CUDA")
  # Link the capture wrapper only into a separate research executable.
  add_executable(capture_scf_si216 EXCLUDE_FROM_ALL
    "${CMAKE_SOURCE_DIR}/tests/capture_scf_si216.c" $<TARGET_OBJECTS:openmx_main> ${_object_files})
  target_link_libraries(capture_scf_si216 PRIVATE openmx_compilation)
  target_compile_options(capture_scf_si216 PRIVATE ${_accelerator} -O3)
  target_link_options(capture_scf_si216 PRIVATE -Wl,--wrap=openmx_eigen_refine_finish)
  openmx_link_program(capture_scf_si216)
  set_target_properties(capture_scf_si216 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/diagnostics")
endif()
if(_backend STREQUAL "HIP")
  openmx_solver_probe(check_dclno_noncol_gpu source/backends/hip/tools)
  openmx_solver_probe(check_krylov_gpu source/backends/hip/tools)
elseif(_have_magma)
  add_executable(magma-refine-smoke EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/tests/magma_mgpu_smoke.cpp")
  set_target_properties(magma-refine-smoke PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/diagnostics" CXX_COMPILER_LAUNCHER "${_cuda_env}")
  target_compile_options(magma-refine-smoke PRIVATE -std=c++17 "-I${NVHPC_CUDA_HOME}/include")
  target_include_directories(magma-refine-smoke PRIVATE "${_native}")
  target_link_libraries(magma-refine-smoke PRIVATE openmx_diagnostic_objects)
  openmx_link_program(magma-refine-smoke)
endif()
