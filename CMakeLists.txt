cmake_minimum_required(VERSION 3.25.2)
project(OpenMXGPU VERSION 4.0 LANGUAGES NONE)
include(cmake/OpenMXBuildType.cmake)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "Use an out-of-source build: cmake -S . -B build/cuda")
endif()

include(CTest)
option(OPENMX_BUILD_APPLICATION "Build the OpenMX application and its dependencies" ON)
set(OPENMX_WORK_DIR "${CMAKE_SOURCE_DIR}/work" CACHE PATH "Directory receiving the built openmx executable")
# A local application install puts openmx directly in work/. Explicit CMake
# prefixes retain the standard bin/ and lib/ layout, including --prefix at
# install time. Keep the managed default in step with OPENMX_WORK_DIR.
set(_openmx_work_install_default OFF)
if(OPENMX_BUILD_APPLICATION)
  if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT OR
     (DEFINED OPENMX_MANAGED_WORK_INSTALL_PREFIX AND
      CMAKE_INSTALL_PREFIX STREQUAL OPENMX_MANAGED_WORK_INSTALL_PREFIX))
    set(CMAKE_INSTALL_PREFIX "${OPENMX_WORK_DIR}" CACHE PATH "OpenMX installation prefix" FORCE)
    set(OPENMX_MANAGED_WORK_INSTALL_PREFIX "${OPENMX_WORK_DIR}" CACHE INTERNAL "Local install prefix selected by OpenMX")
    set(_openmx_work_install_default ON)
  else()
    unset(OPENMX_MANAGED_WORK_INSTALL_PREFIX CACHE)
  endif()
endif()
set(OPENMX_GPU_BACKEND "CUDA" CACHE STRING "Application backend: CUDA (NVIDIA), HIP (AMD), or CPU")
set_property(CACHE OPENMX_GPU_BACKEND PROPERTY STRINGS CUDA HIP CPU)
string(TOUPPER "${OPENMX_GPU_BACKEND}" _backend)
if(_backend STREQUAL "NVIDIA")
  set(_backend CUDA)
elseif(_backend STREQUAL "AMD")
  set(_backend HIP)
elseif(_backend STREQUAL "NONE" OR _backend STREQUAL "HOST")
  set(_backend CPU)
endif()
if(NOT _backend MATCHES "^(CUDA|HIP|CPU)$")
  message(FATAL_ERROR "OPENMX_GPU_BACKEND must be CUDA, HIP or CPU")
endif()
set(OPENMX_GPU_ARCH "" CACHE STRING "GPU architecture (CUDA: auto via nvidia-smi, sm_80, 90, sm_120; HIP: gfx942)")
set(OPENMX_MAKE_OPTIONS "" CACHE STRING "Deprecated compatibility list of NAME=value GPU settings")
include(cmake/OpenMXGPUArchitecture.cmake)
if(OPENMX_BUILD_APPLICATION AND NOT _backend STREQUAL "CPU")
  include(cmake/OpenMXGPUOptions.cmake)
endif()
if(OPENMX_BUILD_APPLICATION AND _backend STREQUAL "CPU" AND DEFINED OPENMX_CORE_BACKEND)
  string(TOUPPER "${OPENMX_CORE_BACKEND}" _cpu_core_backend)
  if(NOT _cpu_core_backend MATCHES "^(SERIAL|OPENMP)$")
    message(FATAL_ERROR "The CPU application requires OPENMX_CORE_BACKEND=SERIAL or OPENMP")
  endif()
endif()
if(OPENMX_BUILD_APPLICATION AND _backend STREQUAL "CUDA")
  include(cmake/OpenMXCUDAOptions.cmake)
  openmx_resolve_cuda_architecture()
endif()
if(OPENMX_BUILD_APPLICATION AND _backend STREQUAL "CPU")
  # Select the host toolchain before Core's project() first enables C++.
  include(cmake/OpenMXCPUOptions.cmake)
elseif(OPENMX_BUILD_APPLICATION AND _backend STREQUAL "HIP")
  include(cmake/OpenMXHIPOptions.cmake)
endif()
# Resolve the architecture before CUDA language / Kokkos configuration, so
# cross-compilation on a login node never needs a device to infer its target.
set(OPENMX_BUILD_JOBS "4" CACHE STRING "Parallel jobs for bundled third-party dependencies")
add_subdirectory(core)
if(NOT OPENMX_BUILD_APPLICATION)
  return()
endif()
string(TOUPPER "${OPENMX_CORE_BACKEND}" _core_backend)
if(_core_backend MATCHES "^(CUDA|HIP|SYCL)$" AND NOT _core_backend STREQUAL _backend)
  message(FATAL_ERROR "The Kokkos accelerator must match OPENMX_GPU_BACKEND")
endif()

find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
option(OPENMX_BUILD_API "Build the C and Fortran 2008 MPI library interfaces" OFF)
option(OPENMX_BUILD_UTILITIES "Build and install post-processing tools with the application" OFF)
option(OPENMX_BUILD_PYTHON_API "Build the Python extension against the CPU library" OFF)
if(OPENMX_BUILD_PYTHON_API)
  if(NOT _backend STREQUAL "CPU")
    message(FATAL_ERROR "OPENMX_BUILD_PYTHON_API requires OPENMX_GPU_BACKEND=CPU")
  endif()
  set(OPENMX_BUILD_API ON)
  find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
endif()
option(OPENMX_COPY_TO_WORK "Copy the successful application build to OPENMX_WORK_DIR" ON)

set(_prepare "${CMAKE_SOURCE_DIR}/tools/prepare_build.py")
set(_prepare_command "${Python3_EXECUTABLE}" "${_prepare}"
    --source-root "${CMAKE_SOURCE_DIR}" --build-root "${CMAKE_BINARY_DIR}"
    --backend "${_backend}")
execute_process(COMMAND ${_prepare_command} RESULT_VARIABLE _result
    OUTPUT_VARIABLE _prepared OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_VARIABLE _error)
if(NOT _result EQUAL 0)
  message(FATAL_ERROR "${_error}")
endif()
set(_native "${CMAKE_BINARY_DIR}/native/source")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_prepare}" "${CMAKE_SOURCE_DIR}/source/application_sources.json"
  "${CMAKE_SOURCE_DIR}/source/backends/hip/sources.json")

if(_backend STREQUAL "CPU")
  include(cmake/OpenMXCPU.cmake)
  add_subdirectory(cmake/utilities)
  set(_application openmx_cpu_application)
else()
  if(NOT OPENMX_BUILD_JOBS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "OPENMX_BUILD_JOBS must be a positive integer")
  endif()
  enable_language(CXX)
  add_library(openmx_task_host OBJECT
    source/openmx_gpu_task_cpu.cpp source/openmx_gpu_task_packet.cpp
    source/openmx_gpu_vector_packet.cpp source/openmx_gpu_bilinear_pack.cpp)
  target_compile_features(openmx_task_host PRIVATE cxx_std_17)
  set_target_properties(openmx_task_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(_backend STREQUAL "HIP")
    include(cmake/OpenMXHIP.cmake)
  endif()
  if(_backend STREQUAL "CUDA")
    enable_language(C)
    add_executable(force_rpath source/force_rpath.c)
  endif()
  add_subdirectory(cmake/gpu)
  set(_application openmx_gpu_application)
endif()

# Publish only successful links, with their matching core and SIMD libraries.
# Copy on every explicit build to restore a removed or replaced work binary.
set(_publish "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/copy_openmx.py")
set(_copy_to_work)
if(OPENMX_COPY_TO_WORK)
  foreach(_library openmx_host_simd openmx_core)
    if(TARGET ${_library})
      list(APPEND _copy_to_work COMMAND ${_publish} "$<TARGET_FILE:${_library}>"
        "${OPENMX_WORK_DIR}/lib/$<TARGET_FILE_NAME:${_library}>")
    endif()
  endforeach()
  list(APPEND _copy_to_work COMMAND ${_publish} "$<TARGET_FILE:${_application}>" "${OPENMX_WORK_DIR}/openmx")
endif()
add_custom_target(openmx ALL
  COMMAND ${_publish} "$<TARGET_FILE:${_application}>" "${CMAKE_BINARY_DIR}/openmx"
  ${_copy_to_work} DEPENDS ${_application} VERBATIM)
# A phony target and a BYPRODUCT with the same name conflict in Ninja.
set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES "${CMAKE_BINARY_DIR}/openmx")
set(_openmx_install_files openmx)
get_property(_install_tools GLOBAL PROPERTY OPENMX_INSTALL_TOOLS)
foreach(tool IN LISTS _install_tools)
  list(APPEND _openmx_install_files "utilities/${tool}")
endforeach()
set(_openmx_install_program [=[
  set(_openmx_install_bindir "${CMAKE_INSTALL_PREFIX}/bin")
  if("@_openmx_work_install_default@" STREQUAL "ON" AND CMAKE_INSTALL_PREFIX STREQUAL [==[@OPENMX_WORK_DIR@]==])
    set(_openmx_install_bindir "${CMAKE_INSTALL_PREFIX}")
  endif()
  foreach(program IN ITEMS @_openmx_install_files@)
    get_filename_component(name "${program}" NAME)
    set(_openmx_installed_program "${_openmx_install_bindir}/${name}")
    execute_process(COMMAND [==[@Python3_EXECUTABLE@]==]
        [==[@CMAKE_SOURCE_DIR@/tools/copy_openmx.py]==]
        "@CMAKE_BINARY_DIR@/${program}" "$ENV{DESTDIR}${_openmx_installed_program}"
        RESULT_VARIABLE _openmx_copy_result ERROR_VARIABLE _openmx_copy_error)
    if(NOT "${_openmx_copy_result}" STREQUAL "0")
      message(FATAL_ERROR "Cannot install openmx: ${_openmx_copy_error}")
    endif()
    message(STATUS "Installing: $ENV{DESTDIR}${_openmx_installed_program}")
    list(APPEND CMAKE_INSTALL_MANIFEST_FILES "${_openmx_installed_program}")
  endforeach()
]=])
string(CONFIGURE "${_openmx_install_program}" _openmx_install_program @ONLY)
install(CODE "${_openmx_install_program}")
install(TARGETS openmx_core LIBRARY DESTINATION lib)

if(BUILD_TESTING)
  add_test(NAME cpu-build-accelerator-boundary
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_cpu_build.py")
  set_tests_properties(cpu-build-accelerator-boundary PROPERTIES LABELS "unit;build" TIMEOUT 120)
  foreach(_host_capacity_backend CUDA HIP)
    add_test(NAME "host-simd-hamiltonian-capacity-${_host_capacity_backend}"
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_hamiltonian_capacity_cpu.py"
        --backend "${_host_capacity_backend}" --core-library "$<TARGET_FILE:openmx_core>")
    set_tests_properties("host-simd-hamiltonian-capacity-${_host_capacity_backend}"
      PROPERTIES LABELS "unit;core;grid;gpu" TIMEOUT 120)
  endforeach()
  add_test(NAME radial-interpolation-endpoints
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_radial_endpoints_cpu.py")
  set_tests_properties(radial-interpolation-endpoints PROPERTIES LABELS "unit;core;host-simd" TIMEOUT 120)
  add_test(NAME cluster-noncol-dense-index
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_cluster_noncol_dense_index_cpu.py")
  set_tests_properties(cluster-noncol-dense-index PROPERTIES LABELS "unit;gpu" TIMEOUT 120)
  add_test(NAME cluster-col-cpu-density
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_cluster_dm_cpu.py")
  set_tests_properties(cluster-col-cpu-density PROPERTIES LABELS "unit;gpu" TIMEOUT 120)
  add_test(NAME cusolver-refinement-architecture-policy
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_cusolver_policy_cpu.py")
  set_tests_properties(cusolver-refinement-architecture-policy PROPERTIES LABELS "unit;gpu" TIMEOUT 120)
  add_test(NAME band-turn-memory-plan
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_band_turn_plan_cpu.py")
  set_tests_properties(band-turn-memory-plan PROPERTIES LABELS "unit;gpu" TIMEOUT 120)
  add_test(NAME gpu-vector-packet-resource-lifecycle
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_vector_packet_memory.py")
  set_tests_properties(gpu-vector-packet-resource-lifecycle PROPERTIES LABELS "unit;gpu" TIMEOUT 180)
  add_test(NAME gpu-task-packet-resource-lifecycle
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_task_packet_memory.py")
  set_tests_properties(gpu-task-packet-resource-lifecycle PROPERTIES LABELS "unit;gpu" TIMEOUT 180)
  add_test(NAME gpu-task-cpu-resource-lifecycle
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_task_cpu_memory.py")
  set_tests_properties(gpu-task-cpu-resource-lifecycle PROPERTIES LABELS "unit;gpu" TIMEOUT 180)
  add_test(NAME gpu-vector-capacity-recovery
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_vector_cpu.py")
  set_tests_properties(gpu-vector-capacity-recovery PROPERTIES LABELS "unit;gpu" TIMEOUT 120)
  add_test(NAME gpu-vector-resource-lifecycle
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_vector_memory_cpu.py")
  set_tests_properties(gpu-vector-resource-lifecycle PROPERTIES LABELS "unit;gpu" TIMEOUT 180)
  add_test(NAME gpu-task-resource-lifecycle
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_task_memory_cpu.py")
  set_tests_properties(gpu-task-resource-lifecycle PROPERTIES LABELS "unit;gpu" TIMEOUT 180)
  add_test(NAME gemmul8-cache-resource-lifecycle
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gemmul8_cache_cpu.py")
  set_tests_properties(gemmul8-cache-resource-lifecycle PROPERTIES LABELS "unit;gpu" TIMEOUT 180)
  add_test(NAME gemmul8-architecture-policy
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gemmul8_policy_cpu.py")
  set_tests_properties(gemmul8-architecture-policy PROPERTIES LABELS "unit;gpu" TIMEOUT 120)
  add_test(NAME gpu-worker-resource-lifecycle
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_worker_memory_cpu.py")
  set_tests_properties(gpu-worker-resource-lifecycle PROPERTIES LABELS "unit;gpu" TIMEOUT 180)
  add_test(NAME gpu-view-resource-lifecycle
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_views_cpu.py")
  set_tests_properties(gpu-view-resource-lifecycle PROPERTIES LABELS "unit;gpu" TIMEOUT 180)
  if(CMAKE_C_COMPILER_LOADED)
    add_executable(openmx_test_restart_layout tests/test_restart_layout.c source/openmx_restart_layout.c)
    target_include_directories(openmx_test_restart_layout PRIVATE source)
    add_test(NAME restart-layout COMMAND openmx_test_restart_layout)
    add_executable(openmx_test_transport_grid tests/test_transport_grid.c)
    target_include_directories(openmx_test_transport_grid PRIVATE source)
    target_link_libraries(openmx_test_transport_grid PRIVATE m)
    add_test(NAME negf-transport-grid COMMAND openmx_test_transport_grid)
    add_executable(openmx_test_gpu_probe_lock tests/test_gpu_probe_lock.c)
    target_include_directories(openmx_test_gpu_probe_lock PRIVATE source)
    add_test(NAME gpu-probe-lock COMMAND openmx_test_gpu_probe_lock)
    set_tests_properties(restart-layout negf-transport-grid gpu-probe-lock PROPERTIES LABELS "unit" TIMEOUT 30)
    add_executable(openmx_test_dc_spinor_cuda tests/test_dc_spinor_cuda.c)
    target_include_directories(openmx_test_dc_spinor_cuda PRIVATE source)
    target_link_libraries(openmx_test_dc_spinor_cuda PRIVATE m)
    add_test(NAME dc-spinor-device-layout COMMAND openmx_test_dc_spinor_cuda)
    set_tests_properties(dc-spinor-device-layout PROPERTIES LABELS "unit;solver" TIMEOUT 30)
    add_executable(openmx_test_unfolding_weights tests/test_unfolding_weights.c)
    target_include_directories(openmx_test_unfolding_weights PRIVATE source)
    target_link_libraries(openmx_test_unfolding_weights PRIVATE m)
    add_test(NAME unfolding-degenerate-weights COMMAND openmx_test_unfolding_weights)
    set_tests_properties(unfolding-degenerate-weights PROPERTIES LABELS "unit;core" TIMEOUT 30)
    add_executable(openmx_test_wannier_rotation tests/test_wannier_rotation.c)
    target_include_directories(openmx_test_wannier_rotation PRIVATE source)
    target_link_libraries(openmx_test_wannier_rotation PRIVATE m)
    add_test(NAME wannier-rotations COMMAND openmx_test_wannier_rotation)
    add_executable(openmx_test_exx_anderson tests/test_exx_anderson.c)
    target_include_directories(openmx_test_exx_anderson PRIVATE source)
    target_link_libraries(openmx_test_exx_anderson PRIVATE m)
    add_test(NAME exx-anderson-qr COMMAND openmx_test_exx_anderson)
    set_tests_properties(exx-anderson-qr PROPERTIES LABELS "unit;exx" TIMEOUT 30)
  endif()
  add_test(NAME exx-device-product
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_exx_device_product.py")
  set_tests_properties(exx-device-product PROPERTIES LABELS "unit;gpu" TIMEOUT 180)
  add_test(NAME exx-host-product
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_exx_host_product.py")
  set_tests_properties(exx-host-product PROPERTIES LABELS "unit" TIMEOUT 900)
  add_test(NAME eigen-refine-resource-lifecycle
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_eigen_refine_faults.py"
      --core-library "$<TARGET_FILE:openmx_core>")
  set_tests_properties(eigen-refine-resource-lifecycle PROPERTIES LABELS "unit" TIMEOUT 120)
  add_test(NAME cuda-stack-build-recovery
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_kernel_stack_build.py")
  set_tests_properties(cuda-stack-build-recovery PROPERTIES LABELS "unit;build" TIMEOUT 120)
  add_test(NAME build-backend-isolation
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_unified_build.py")
  add_test(NAME environment-registry
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_env_registry_cpu.py")
  set_tests_properties(environment-registry PROPERTIES LABELS "unit" TIMEOUT 120)
  add_test(NAME gpu-suite-environment
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_gpu_suite_environment.py")
  set_tests_properties(gpu-suite-environment PROPERTIES LABELS "unit;benchmark" TIMEOUT 90)
  add_test(NAME nc-block-indices
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_nc_indices_cpu.py")
  set_tests_properties(nc-block-indices PROPERTIES LABELS "unit" TIMEOUT 600)
  add_test(NAME force-invocation-lifetime
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_force_lifetime_cpu.py")
  set_tests_properties(force-invocation-lifetime PROPERTIES LABELS "unit;force"
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>" TIMEOUT 120)
  add_test(NAME force3-points-threading
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_force3_points_threads_cpu.py")
  set_tests_properties(force3-points-threading PROPERTIES LABELS "unit;force" TIMEOUT 60)
  add_test(NAME force-spin-trace-calls
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_force_traces_cpu.py")
  set_tests_properties(force-spin-trace-calls PROPERTIES LABELS "unit;force"
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>" TIMEOUT 120)
  add_test(NAME core-hole-force-views COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_core_hole_force_cpu.py" "$<TARGET_FILE:openmx_core>")
  set_tests_properties(core-hole-force-views PROPERTIES LABELS "unit;force" TIMEOUT 180)
  add_test(NAME projector-force-views COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_projector_force_cpu.py" "$<TARGET_FILE:openmx_core>")
  set_tests_properties(projector-force-views PROPERTIES LABELS "unit;force" TIMEOUT 180)
  add_test(NAME force-hnl-gpu-archives COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_force_hnl_gpu_cpu.py" "$<TARGET_FILE:openmx_core>")
  set_tests_properties(force-hnl-gpu-archives PROPERTIES LABELS "unit;force" TIMEOUT 180)
  add_test(NAME force-hnl-gpu-batches COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_force_hnl_batch_cpu.py" "$<TARGET_FILE:openmx_core>")
  set_tests_properties(force-hnl-gpu-batches PROPERTIES LABELS "unit;force" TIMEOUT 180)
  add_test(NAME force-vna-gpu-resources COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_force_vna_gpu_cpu.py" "$<TARGET_FILE:openmx_core>")
  set_tests_properties(force-vna-gpu-resources PROPERTIES LABELS "unit;force" TIMEOUT 180)
  foreach(_force_fixture IN ITEMS stream case1 case1_turns)
    add_test(NAME "force-vna-${_force_fixture}-packing" COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/tests/run_force4b_${_force_fixture}_cpu.py")
    set_tests_properties("force-vna-${_force_fixture}-packing" PROPERTIES LABELS "unit;force" TIMEOUT 120)
  endforeach()
  add_test(NAME projector-capacity-recovery COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_projector_recovery_cpu.py")
  set_tests_properties(projector-capacity-recovery PROPERTIES LABELS "unit;force" TIMEOUT 120)
  set_tests_properties(projector-capacity-recovery PROPERTIES
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>")
  add_test(NAME nonlocal-invocation-lifetime
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_nonlocal_lifetime_cpu.py")
  set_tests_properties(nonlocal-invocation-lifetime PROPERTIES LABELS "unit;integrals"
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>" TIMEOUT 120)
  add_test(NAME cmake-driver
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_cmake_driver.py")
  add_test(NAME scf-regression-gates
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_scf_regression.py")
  set_tests_properties(scf-regression-gates PROPERTIES LABELS "unit;scf" TIMEOUT 30)
  add_test(NAME arm-cpu-validation
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_arm_cpu_validation.py")
  set_tests_properties(arm-cpu-validation PROPERTIES LABELS "unit;cpu" TIMEOUT 30)
  add_test(NAME gpu-error-boundary
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_error_cpu.py")
  add_test(NAME force-recovery-failures
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_force_recovery_failures.py")
  set_tests_properties(force-recovery-failures PROPERTIES
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>" LABELS "unit;force" TIMEOUT 120)
  add_test(NAME mgpu-runtime
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_mgpu_runtime_cpu.py")
  add_test(NAME mgpu-gemm
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_mgpu_gemm_cpu.py")
  set_tests_properties(gpu-error-boundary mgpu-runtime mgpu-gemm PROPERTIES TIMEOUT 180)
  add_test(NAME atomic-hartree-interpolation COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_atomic_hartree_cpu.py")
  set_tests_properties(atomic-hartree-interpolation PROPERTIES TIMEOUT 120)
  add_test(NAME orbital-evaluation COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_orbital_evaluation_cpu.py" "$<TARGET_FILE:openmx_core>")
  set_tests_properties(orbital-evaluation PROPERTIES TIMEOUT 180 LABELS "unit;orbitals")
  add_test(NAME gaunt-coefficients COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_gaunt_cpu.py")
  set_tests_properties(gaunt-coefficients PROPERTIES TIMEOUT 120 LABELS "unit;basis")
  add_test(NAME angular-momentum COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_angular_momentum_cpu.py" "$<TARGET_FILE:openmx_core>")
  set_tests_properties(angular-momentum PROPERTIES TIMEOUT 120 LABELS "unit;orbitals")
  add_test(NAME local-basis-contraction COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_local_contraction.py")
  set_tests_properties(local-basis-contraction PROPERTIES TIMEOUT 60 LABELS "unit;orbitals")
  add_test(NAME suite-output COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/test_suite_output.py")
  set_tests_properties(suite-output PROPERTIES TIMEOUT 30 LABELS "unit")
  add_test(NAME hubbard-force-views COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/tests/run_hubbard_force_cpu.py" "$<TARGET_FILE:openmx_core>")
  set_tests_properties(hubbard-force-views PROPERTIES TIMEOUT 180 LABELS "unit")
  add_test(NAME dftd3-interpolation
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_dftd3_interpolation_cpu.py")
  set(_dense_kernel_test "${CMAKE_SOURCE_DIR}/tests/run_gpu_dense_workers_cpu.py")
  set(_worker_admission_test "${CMAKE_SOURCE_DIR}/tests/run_gpu_workers_cpu.py")
  set(_integral_thread_test "${CMAKE_SOURCE_DIR}/tests/run_integral_threading_cpu.py")
  set(_vna_workspace_test "${CMAKE_SOURCE_DIR}/tests/run_vna_workspace_cpu.py")
  if(_backend STREQUAL "HIP")
    set(_dense_kernel_test "${CMAKE_BINARY_DIR}/native/tests/run_gpu_dense_workers_cpu.py")
    set(_worker_admission_test "${CMAKE_BINARY_DIR}/native/tests/run_gpu_workers_cpu.py")
    set(_integral_thread_test "${CMAKE_BINARY_DIR}/native/tests/run_integral_threading_cpu.py")
  endif()
  add_test(NAME dense-kernel-indexing COMMAND "${Python3_EXECUTABLE}" "${_dense_kernel_test}")
  add_test(NAME gpu-worker-admission COMMAND "${Python3_EXECUTABLE}" "${_worker_admission_test}")
  add_test(NAME integral-threading COMMAND "${Python3_EXECUTABLE}" "${_integral_thread_test}")
  set_tests_properties(integral-threading PROPERTIES
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>" TIMEOUT 120)
  add_test(NAME vna-workspace-integrals COMMAND "${Python3_EXECUTABLE}" "${_vna_workspace_test}")
  set_tests_properties(vna-workspace-integrals PROPERTIES
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>;OPENMX_VNA_SOURCE=${_native}/Set_ProExpn_VNA.c" TIMEOUT 120)
  add_test(NAME vna-preparation COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_vna_preparation_cpu.py")
  set_tests_properties(vna-preparation PROPERTIES
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>;OPENMX_VNA_SOURCE=${_native}/Set_ProExpn_VNA.c" TIMEOUT 120)
  add_test(NAME dsvna-workspace-integrals COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_dsvna_workspace_cpu.py")
  set_tests_properties(dsvna-workspace-integrals PROPERTIES
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>;OPENMX_VNA_SOURCE=${_native}/Set_ProExpn_VNA.c" TIMEOUT 120)
  add_test(NAME vna-stage-status COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_vna_status_cpu.py")
  set_tests_properties(vna-stage-status PROPERTIES
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>" TIMEOUT 120)
  add_test(NAME hvna-workspace-integrals COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_hvna_workspace_cpu.py")
  set_tests_properties(hvna-workspace-integrals PROPERTIES
    ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>;OPENMX_VNA_SOURCE=${_native}/Set_ProExpn_VNA.c" TIMEOUT 180)
  find_program(OPENMX_TEST_MPICC NAMES mpicc ${_cuda_mpi_search})
  if(OPENMX_TEST_MPICC)
    find_program(OPENMX_TEST_MPICXX NAMES mpicxx mpic++ ${_cuda_mpi_search})
    find_program(OPENMX_TEST_MPIEXEC NAMES mpirun mpiexec ${_cuda_mpi_search})
    if(OPENMX_TEST_MPIEXEC)
      add_test(NAME md-atom-exchange-mpi COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/tests/run_native_mpi.py" tests/md_atoms_mpi.c source/openmx_md_step.c)
      add_test(NAME comm-worlds-mpi COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/tests/run_native_mpi.py" tests/comm_worlds_mpi.c source/Make_Comm_Worlds.c)
      add_test(NAME row-allgather-mpi COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/tests/run_native_mpi.py" tests/mpi_rows.c)
      add_test(NAME packed-hs-mpi COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/tests/run_native_mpi.py" tests/packed_hs_mpi.c
        source/Get_OneD_HS_Col.c source/openmx_hamiltonian_cache.c)
      add_test(NAME run-timing-mpi COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/tests/run_native_mpi.py" tests/run_timing_mpi.c source/Output_CompTime.c)
      set_tests_properties(md-atom-exchange-mpi comm-worlds-mpi row-allgather-mpi packed-hs-mpi
        run-timing-mpi PROPERTIES
        ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>;MPICC=${OPENMX_TEST_MPICC};MPIEXEC=${OPENMX_TEST_MPIEXEC}"
        LABELS "unit;mpi" TIMEOUT 100 PROCESSORS 4)
    endif()
    if(OPENMX_TEST_MPICXX AND OPENMX_TEST_MPIEXEC)
      add_test(NAME gpu-vector-packet-mpi COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/tests/run_gpu_vector_packet_mpi.py")
      set_tests_properties(gpu-vector-packet-mpi PROPERTIES
        ENVIRONMENT "MPICC=${OPENMX_TEST_MPICC};MPICXX=${OPENMX_TEST_MPICXX};MPIEXEC=${OPENMX_TEST_MPIEXEC}"
        LABELS "unit;gpu;mpi" TIMEOUT 150 PROCESSORS 6)
      add_test(NAME gpu-task-packet-mpi COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/tests/run_gpu_task_packet_mpi.py")
      set_tests_properties(gpu-task-packet-mpi PROPERTIES
        ENVIRONMENT "MPICC=${OPENMX_TEST_MPICC};MPICXX=${OPENMX_TEST_MPICXX};MPIEXEC=${OPENMX_TEST_MPIEXEC}"
        LABELS "unit;gpu;mpi" TIMEOUT 150 PROCESSORS 6)
    endif()
    add_test(NAME projector-exchange-mpi COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/tests/run_projector_exchange_mpi.py")
    set_tests_properties(projector-exchange-mpi PROPERTIES
      ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>;MPICC=${OPENMX_TEST_MPICC}"
      TIMEOUT 200 PROCESSORS 4)
    add_test(NAME vna-exchange-mpi COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/tests/run_vna_exchange_mpi.py")
    set_tests_properties(vna-exchange-mpi PROPERTIES
      ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>;MPICC=${OPENMX_TEST_MPICC}"
      TIMEOUT 380 PROCESSORS 4)
    add_test(NAME band-kpath-packing-mpi COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/tests/run_band_kpath_mpi.py")
    set_tests_properties(band-kpath-packing-mpi PROPERTIES
      ENVIRONMENT "MPICC=${OPENMX_TEST_MPICC}" LABELS "unit;mpi" TIMEOUT 90 PROCESSORS 4)
    add_test(NAME reciprocal-archive-mpi COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/tests/run_reciprocal_archive_mpi.py")
    set_tests_properties(reciprocal-archive-mpi PROPERTIES
      ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>;MPICC=${OPENMX_TEST_MPICC}"
      TIMEOUT 200 PROCESSORS 4)
    if(_backend STREQUAL "CUDA" AND OPENMX_TEST_MPICC STREQUAL "${NVHPC_MPI_BIN}/mpicc")
      # HPC-X invokes nvc/nvc++ by name even with an absolute path to mpicc.
      foreach(_test md-atom-exchange-mpi comm-worlds-mpi row-allgather-mpi packed-hs-mpi gpu-vector-packet-mpi gpu-task-packet-mpi
                    projector-exchange-mpi vna-exchange-mpi band-kpath-packing-mpi reciprocal-archive-mpi)
        if(TEST ${_test})
          set_property(TEST ${_test} APPEND PROPERTY ENVIRONMENT_MODIFICATION ${_cuda_mpi_environment})
        endif()
      endforeach()
    endif()
  endif()
  if(_backend STREQUAL "CUDA")
    add_test(NAME orbital-spline-boundaries COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/tests/run_orbital_spline_cpu.py")
    set_tests_properties(orbital-spline-boundaries PROPERTIES
      ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>" TIMEOUT 120)
    add_test(NAME orbital-device-tables COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/tests/run_orbs_grid_boundaries.py")
    add_test(NAME orbital-compact-gathers COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/tests/run_orbs_grid_chunks_cpu.py")
    set_tests_properties(orbital-device-tables orbital-compact-gathers PROPERTIES TIMEOUT 120)
    add_test(NAME force-archive-recovery
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_force4b_archived_cpu.py")
    set_tests_properties(force-archive-recovery PROPERTIES
      ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>" LABELS "unit;force" TIMEOUT 120)
    add_test(NAME vna-archive-recovery
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_setpro_archived_cpu.py")
    add_test(NAME vna-batch-budget
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_setpro_batch_cpu.py")
  endif()
  if(_backend STREQUAL "HIP")
    if(OPENMX_TEST_MPICC AND _core_backend STREQUAL "HIP")
      string(JOIN "," _vector_test_arch ${CMAKE_HIP_ARCHITECTURES})
      add_test(NAME hip-vector-reductions
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_gpu_vector_reductions_hip.py"
          --rocm "${CMAKE_HIP_COMPILER_ROCM_ROOT}" --cc "${CMAKE_HIP_COMPILER}"
          --arch "${_vector_test_arch}" --mpicc "${OPENMX_TEST_MPICC}")
      set_tests_properties(hip-vector-reductions PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE"
        LABELS "gpu;integration" TIMEOUT 240)
      add_test(NAME hip-force-reductions
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_force_reductions_hip.py"
          --rocm "${CMAKE_HIP_COMPILER_ROCM_ROOT}" --cc "${CMAKE_HIP_COMPILER}"
          --arch "${_vector_test_arch}" --mpicc "${OPENMX_TEST_MPICC}")
      set_tests_properties(hip-force-reductions PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE"
        LABELS "gpu;integration" TIMEOUT 240)
      add_test(NAME hip-density-precision
        COMMAND "${CMAKE_COMMAND}" -E env
          "ROCM=${CMAKE_HIP_COMPILER_ROCM_ROOT}" "ARCH=${_vector_test_arch}"
          "CC=${CMAKE_C_COMPILER}" "OUT=${CMAKE_BINARY_DIR}/density-precision"
          bash "${CMAKE_SOURCE_DIR}/source/backends/hip/tools/run_check_density_df_hip.sh")
      set_tests_properties(hip-density-precision PROPERTIES
        LABELS "gpu;integration" TIMEOUT 240)
      add_test(NAME hip-setham-capacity
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/run_setham_capacity_hip.py"
          --rocm "${CMAKE_HIP_COMPILER_ROCM_ROOT}" --cc "${CMAKE_HIP_COMPILER}"
          --arch "${_vector_test_arch}" --mpicc "${OPENMX_TEST_MPICC}"
          --core-library "$<TARGET_FILE:openmx_core>")
      set_tests_properties(hip-setham-capacity PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE"
        LABELS "gpu;integration" TIMEOUT 240)
    endif()
    add_test(NAME hip-vna-archive
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_BINARY_DIR}/native/tests/run_setpro_hvna_cpu.py" --sanitize)
    set_tests_properties(hip-vna-archive PROPERTIES
      ENVIRONMENT "OPENMX_CORE_LIBRARY=$<TARGET_FILE:openmx_core>" TIMEOUT 120)
    # Exercise the HIP solver state and failure paths even on a build host
    # without a device. The harnesses link the same LP64 LAPACK as the tests above.
    set(_hip_solver_tests)
    foreach(_script IN ITEMS krylov_gpu_fallback dc_gpu_solver_check dclno_solver_retry dclno_noncol_retry)
      string(REPLACE "_" "-" _name "hip-${_script}")
      add_test(NAME "${_name}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_BINARY_DIR}/native/tests/run_${_script}.py" --sanitize)
      list(APPEND _hip_solver_tests "${_name}")
    endforeach()
    if(OPENMX_TEST_MPICC)
      add_test(NAME hip-eigen-gpu-failure
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_BINARY_DIR}/native/tests/run_eigen_gpu_failure.py"
                --cc "${OPENMX_TEST_MPICC}" --rocm "${CMAKE_HIP_COMPILER_ROCM_ROOT}"
                --core-library "$<TARGET_FILE:openmx_core>")
      list(APPEND _hip_solver_tests hip-eigen-gpu-failure)
    endif()
    set_tests_properties(${_hip_solver_tests} PROPERTIES LABELS "unit;solver" TIMEOUT 120
      ENVIRONMENT "OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1;BLIS_NUM_THREADS=1;OMP_NUM_THREADS=1")
    if(_hip_lapack_link)
      set_property(TEST ${_hip_solver_tests} APPEND PROPERTY
        ENVIRONMENT "LAPACK_LIBS=${_hip_rpaths} ${_hip_lapack_link}")
    endif()
    # The driver scripts need the projected source overlay next to them.
    # Refresh that projection once per test run, including ctest -R.
    add_test(NAME hip-refresh-test-projection COMMAND ${_prepare_command})
    set_tests_properties(hip-refresh-test-projection PROPERTIES
      FIXTURES_SETUP hip_projection RUN_SERIAL TRUE TIMEOUT 120)
    set(_overlay_tests dense-kernel-indexing gpu-worker-admission integral-threading
      hip-vna-archive ${_hip_solver_tests})
    foreach(_test IN ITEMS mi300a_k_waves_cpu mi300a_build_cache_cpu mi300a_dm_waves_cpu gemmul8_arch_policy nc_mi300a_policy_cpu band_noncol_refine_flow_cpu mi300a_rank_launcher runtest_paths_cpu rocm_runtime_paths_cpu elpa_cptr_interop_cpu deviceless_cleanup_cpu)
      add_test(NAME "hip-${_test}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_BINARY_DIR}/native/tests/run_${_test}.py")
      list(APPEND _overlay_tests "hip-${_test}")
    endforeach()
    set_tests_properties(${_overlay_tests} PROPERTIES FIXTURES_REQUIRED hip_projection)
  endif()
endif()
message(STATUS "OpenMX backend: ${_backend}; source projection: ${_native}")
