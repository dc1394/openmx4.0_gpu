# Exercise the real application target policies without loading an accelerator
# compiler. Generate compile_commands.json, then build just the host probe.
cmake_minimum_required(VERSION 3.25.2)
project(OpenMXBuildProbe LANGUAGES C CXX)
include("${ROOT}/cmake/OpenMXGPUOptions.cmake")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(_native "${CMAKE_BINARY_DIR}/src")
set(_private "${_native}/third_party")
set(GEMMUL8_DIR "${_private}/GEMMul8")
set(_units DFTD3vdW_init.c Total_Energy.c openmx_grid_assembly.c Force.c
  Set_Hamiltonian.c Set_Density_Grid.c Set_Density_Grid_GPU.c
  openmx_band_kpath_cpu.cpp openmx_gpu_vector_worker.cpp openmx_mo_grid.cpp
  openmx_gpu_views.cpp openmx_gpu_task_worker.cpp elpa_cosma_memory.cpp
  openmx_md_gpu.cu openmx_mgpu_gemm.cu openmx_mgpu_runtime.cu)
if(_backend STREQUAL "CUDA")
  set(_acc_flags -acc -gpu=cc80)
  set(_sm 80)
  set(_cuda_images 80-real)
  set(MPICC "${CMAKE_C_COMPILER}")
  set(GPUSOLVER2_HOST_CXX "${CMAKE_CXX_COMPILER}")
else()
  set(OPENMX_GPU_ARCH gfx942)
  set(OPENMX_HIP_ROCM_ROOT /opt/rocm)
  list(APPEND _units orbs_otf_hip.cu)
endif()
file(MAKE_DIRECTORY "${GEMMUL8_DIR}/src/worksize/cu_recipe")
foreach(unit IN LISTS _units)
  file(TOUCH "${_native}/${unit}")
endforeach()
foreach(unit openmx_magma_mgpu.cpp gemmul8_openmx.cu openmx_elpa_cpu.c elpa_cosma_bridge.c
    Poisson.c Poisson_ESM.c Stress.c TRAN_Poisson.c TRAN_CDen_Main.c TRAN_Set_Electrode_Grid.c Cluster_DFT_Col.c)
  file(TOUCH "${_native}/${unit}")
endforeach()
file(TOUCH "${GEMMUL8_DIR}/src/worksize/cu_recipe/memory_saving.cu")
add_custom_target(gpusolver2-stack)
add_custom_target(fftw3)
include("${ROOT}/cmake/gpu/Devices.cmake")
get_source_file_property(device_language "${_native}/openmx_md_gpu.cu" LANGUAGE)
if(NOT device_language STREQUAL _backend)
  message(FATAL_ERROR "Wrong device frontend: ${device_language}")
endif()
if(_backend STREQUAL "CUDA")
  get_target_property(images openmx_device CUDA_ARCHITECTURES)
  if(NOT images STREQUAL "80-real")
    message(FATAL_ERROR "CUDA target lost the requested image")
  endif()
endif()
# These units are not compiled. Let the standard C++ generator emit their
# source/target flags on hosts without ROCm or NVHPC.
set_source_files_properties(${_device_units} ${_gemmul8} PROPERTIES LANGUAGE CXX)
include("${ROOT}/cmake/gpu/Host.cmake")

# The post-processing tools are generated from their real sources, not built.
if(_backend STREQUAL "CUDA")
  add_library(OpenMX::io INTERFACE IMPORTED)
  set(_application_sources "${_native}")
  set(_native "${ROOT}/source")
  add_subdirectory("${ROOT}/cmake/utilities" utilities)
  set(_native "${_application_sources}")
endif()

# Exercise actual transitive header rebuilds on a small host translation unit.
file(WRITE "${_native}/registry.h" "#define VALUE 17\n")
file(WRITE "${_native}/wrapper.h" "#include \"registry.h\"\n")
file(WRITE "${_native}/probe.c" "#include \"wrapper.h\"\nint main(void){return VALUE;}\n")
add_executable(probe "${_native}/probe.c")
target_link_libraries(probe PRIVATE openmx_compilation)
