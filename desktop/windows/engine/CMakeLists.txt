cmake_minimum_required(VERSION 3.25.2)
project(OpenMXWindowsCPU LANGUAGES C CXX Fortran)
if(NOT MINGW OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Use the native x64 UCRT64 GCC / GFortran toolchain")
endif()
get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(src "${root}/source")
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(OpenMP REQUIRED COMPONENTS C CXX)
find_path(mpi_inc mpi.h REQUIRED)
find_library(mpi_lib msmpi REQUIRED)
find_library(mpi_fortran msmpifec REQUIRED)
find_library(blas_lib openblas REQUIRED)
find_library(scalapack_lib scalapack REQUIRED)
find_library(fftw_lib fftw3 REQUIRED)

set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(OPENMX_CORE_BACKEND SERIAL CACHE STRING "" FORCE)
set(OPENMX_CORE_HOST_SIMD OFF CACHE BOOL "" FORCE)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
add_subdirectory("${root}/core" core)

set(adapter "${CMAKE_CURRENT_BINARY_DIR}/cpu_adapter.cpp")
set(manifest "${CMAKE_CURRENT_BINARY_DIR}/sources.json")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env PYTHONUTF8=1
  "${Python3_EXECUTABLE}" "${root}/tools/prepare_cpu_adapter.py" --output "${adapter}"
  --manifest "${manifest}" --source-root "${src}" COMMAND_ERROR_IS_FATAL ANY)
file(READ "${manifest}" sources_json)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${src}/Makefile" "${root}/tools/prepare_cpu_adapter.py")
foreach(kind sources kernels)
  string(JSON count LENGTH "${sources_json}" ${kind})
  math(EXPR last "${count}-1")
  foreach(i RANGE ${last})
    string(JSON path GET "${sources_json}" ${kind} ${i})
    file(TO_CMAKE_PATH "${path}" path)
    if(kind STREQUAL "kernels")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    elseif(NOT path MATCHES "/(elpa_cosma_bridge|openmx_elpa_cpu|openmx_host_memory)\\.c$")
      list(APPEND application "${path}")
    endif()
  endforeach()
endforeach()

add_library(windows_solver STATIC scalapack_solver.c)
target_include_directories(windows_solver PRIVATE "${src}" "${mpi_inc}")
target_compile_definitions(windows_solver PRIVATE OPENMX_GPU_BACKEND=0 MSMPI_VER=0xA01)
target_link_libraries(windows_solver PUBLIC "${scalapack_lib}" "${blas_lib}" "${mpi_fortran}" "${mpi_lib}")
add_executable(openmx_windows_cpu ${application} "${adapter}" entry.c platform.c
  "${src}/backends/cpu/device.c" "${src}/backends/cpu/fortran_runtime.f90")
set_target_properties(openmx_windows_cpu PROPERTIES OUTPUT_NAME openmx_cpu C_STANDARD 11
  C_STANDARD_REQUIRED YES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES LINKER_LANGUAGE CXX)
set_source_files_properties("${src}/openmx.c" PROPERTIES COMPILE_DEFINITIONS main=openmx_calculation_main)
target_compile_definitions(openmx_windows_cpu PRIVATE OPENMX_GPU_BACKEND=0 OPENMX_WINDOWS_SCALAPACK=1
  OPENMX_CPU_SCALAPACK_BLOCK_SIZE=128 OPENMX_EXX_HOST_BLAS_OPENBLAS MSMPI_VER=0xA01)
target_compile_options(openmx_windows_cpu PRIVATE
  "$<$<COMPILE_LANGUAGE:C>:-fcommon;-include;openmx_windows_compat.h;-ffp-contract=off>"
  "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>")
# Flush the CRT descriptor on Windows, preserving the upstream fsync checks.
foreach(unit IN ITEMS Unfolding_Bands.c OutData.c OutData_Binary.c TRAN_Channel_Output.c
                      TRAN_CDen_Main.c openmx_mo_grid.cpp)
  set_property(SOURCE "${src}/${unit}" APPEND PROPERTY COMPILE_DEFINITIONS fsync=_commit)
  set_property(SOURCE "${src}/${unit}" APPEND PROPERTY COMPILE_OPTIONS -include io.h)
endforeach()
target_link_options(openmx_windows_cpu PRIVATE "-Wl,--stack,67108864")
target_include_directories(openmx_windows_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${src}/backends/cpu/include" "${src}" "${mpi_inc}")
target_link_libraries(openmx_windows_cpu PRIVATE OpenMX::core windows_solver
  OpenMP::OpenMP_C OpenMP::OpenMP_CXX "${fftw_lib}")
add_custom_command(TARGET openmx_windows_cpu POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:openmx_core> $<TARGET_FILE_DIR:openmx_windows_cpu>
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:openmx_host_simd> $<TARGET_FILE_DIR:openmx_windows_cpu>)
add_executable(windows_mpi_numerics "${root}/tests/cpu_numerics.c")
target_include_directories(windows_mpi_numerics PRIVATE "${src}" "${mpi_inc}")
target_compile_definitions(windows_mpi_numerics PRIVATE MSMPI_VER=0xA01)
target_link_libraries(windows_mpi_numerics PRIVATE windows_solver)
