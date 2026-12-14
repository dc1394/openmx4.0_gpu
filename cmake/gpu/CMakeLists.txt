# The application mixes vendor compilers with the standard host C++ core.
# Restrict all language-specific settings to this directory.
enable_language(C)
# NVHPC and the ROCm offload linker report temporary registration/image
# objects in the link depfile and delete them at exit. Rely on CMake's
# target and library dependencies here. Keep compiler depfiles enabled.
set(CMAKE_LINK_DEPENDS_USE_LINKER FALSE)
set(_third "${CMAKE_SOURCE_DIR}/source/third_party")
set(_private "${_native}/third_party")
set(_hip_deps "${_third}/hip")
set(_gpu_build "${_native}/build")
openmx_gpu_setting(GEMMUL8_DIR "${_third}/GEMMul8")
if(NOT EXISTS "${GEMMUL8_DIR}/include/gemmul8.hpp")
  include(FetchContent)
  FetchContent_Declare(openmx_gemmul8
    GIT_REPOSITORY https://github.com/RIKEN-RCCS/GEMMul8.git
    GIT_TAG d8d390125964c7f1c60d5f1e0e5d9656e5614852
    SOURCE_SUBDIR openmx-header-only)
  FetchContent_MakeAvailable(openmx_gemmul8)
  set(GEMMUL8_DIR "${openmx_gemmul8_SOURCE_DIR}")
endif()
openmx_gpu_setting(MAGMA_ARCHIVE "${_hip_deps}/magma/magma-2.10.0.tar.gz")
if(_backend STREQUAL "HIP")
  set(ENV{ROCM_PATH} "${OPENMX_HIP_ROCM_ROOT}")
  enable_language(HIP)
  include(HipMagma.cmake)
else()
  enable_language(CUDA)
  include(CudaToolkit.cmake)
endif()

include(SolverStack.cmake)
if(_backend STREQUAL "CUDA")
  include(Fftw.cmake)
  include(CudaMagma.cmake)
endif()

file(READ "${CMAKE_SOURCE_DIR}/source/application_sources.json" _application_json)
string(TOLOWER "${_backend}" _vendor)
set(_units)
foreach(group shared ${_vendor})
  string(JSON n LENGTH "${_application_json}" "${group}")
  math(EXPR last "${n} - 1")
  foreach(i RANGE 0 ${last})
    string(JSON unit GET "${_application_json}" "${group}" ${i})
    if(unit IN_LIST _units)
      message(FATAL_ERROR "Duplicate OpenMX source: ${unit}")
    endif()
    list(APPEND _units "${unit}")
  endforeach()
endforeach()
list(LENGTH _units _count)
message(STATUS "OpenMX ${_backend} application: ${_count} translation units")
list(REMOVE_ITEM _units openmx.c openmx_gpu_task_cpu.cpp openmx_gpu_task_packet.cpp
  openmx_gpu_vector_packet.cpp openmx_gpu_bilinear_pack.cpp)
if(_backend STREQUAL "HIP")
  separate_arguments(_mpi_c UNIX_COMMAND "${_hip_C_flags}")
endif()
include(Devices.cmake)

add_custom_target(openmx_gpu_libraries DEPENDS openmx_gemmul8 gpusolver2-stack)
if(_backend STREQUAL "HIP" OR _build_magma)
  add_dependencies(openmx_gpu_libraries magma-stack)
endif()
if(_backend STREQUAL "CUDA")
  add_dependencies(openmx_gpu_libraries fftw3)
endif()

include(Host.cmake)
include(Link.cmake)
include(Diagnostics.cmake)

add_subdirectory(../utilities "${CMAKE_BINARY_DIR}/cmake/utilities")
openmx_check_gpu_settings()
