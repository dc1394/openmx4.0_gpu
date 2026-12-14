add_library(openmx_vendor_cxx OBJECT ${_cpp})
target_compile_options(openmx_vendor_cxx PRIVATE -std=c++17 -O3 -fopenmp)
set_property(SOURCE "${_native}/openmx_band_kpath_cpu.cpp" APPEND PROPERTY COMPILE_OPTIONS -fPIC)
set_property(SOURCE "${_native}/openmx_gpu_vector_worker.cpp" APPEND PROPERTY
  COMPILE_OPTIONS ${_accelerator} ${_mpi_c} ${_cpu_flags})
set_property(SOURCE "${_native}/openmx_gpu_vector_worker.cpp" APPEND PROPERTY INCLUDE_DIRECTORIES ${_includes})
if(_backend STREQUAL "CUDA")
  set(CMAKE_CXX_COMPILER "${NVHPC_COMPILER_BIN}/nvc++")
  set_property(TARGET openmx_vendor_cxx PROPERTY CXX_COMPILER_LAUNCHER ${_cuda_env})
  set_property(SOURCE "${_native}/openmx_band_kpath_cpu.cpp" "${_native}/openmx_mo_grid.cpp"
    APPEND PROPERTY COMPILE_OPTIONS -Mnofma ${_cpu_flags})
  set_property(SOURCE "${_native}/openmx_mo_grid.cpp" APPEND PROPERTY COMPILE_OPTIONS ${_mpi_c})
else()
  separate_arguments(_mpi_cxx UNIX_COMMAND "${_hip_CXX_flags}")
  set_property(SOURCE "${_native}/openmx_mo_grid.cpp" APPEND PROPERTY COMPILE_OPTIONS ${_mpi_cxx})
  set_property(SOURCE "${_native}/openmx_gpu_vector_worker.cpp" "${_native}/openmx_mo_grid.cpp"
    APPEND PROPERTY COMPILE_DEFINITIONS __HIP_PLATFORM_AMD__)
  set_property(SOURCE "${_native}/openmx_band_kpath_cpu.cpp" "${_native}/openmx_mo_grid.cpp"
    APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()
