# Kokkos 5.2.2 SIMD includes Kokkos_Core.hpp, whose CUDA/HIP configuration
# requires a device compiler even for host functions. Build a private SERIAL
# Kokkos configuration in an isolated shared library, using ordinary C++.
# Hidden C++/Kokkos symbols and a POD-only C ABI prevent configuration/ODR leaks.
option(OPENMX_CORE_HOST_SIMD "Build Kokkos host SIMD variants with safe runtime dispatch" ON)
option(OPENMX_CORE_HOST_SVE "Build ARM SVE host SIMD variants when supported by the compiler" ON)
set(OPENMX_HOST_SIMD_CXX_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH
    "Ordinary C++20 compiler for CPU SIMD (not nvcc_wrapper/hipcc)")
set(OPENMX_HOST_SIMD_TUNE "" CACHE STRING "Optional -mtune CPU for all isolated host SIMD variants; does not change their ISA")
include(ExternalProject)
set(_host_build "${CMAKE_CURRENT_BINARY_DIR}/host-simd")
set(_host_library "${_host_build}/lib/${CMAKE_SHARED_LIBRARY_PREFIX}openmx_host_simd${CMAKE_SHARED_LIBRARY_SUFFIX}")
set(_host_cmake_args
    "-DCMAKE_CXX_COMPILER:FILEPATH=${OPENMX_HOST_SIMD_CXX_COMPILER}"
    "-DCMAKE_CXX_FLAGS:STRING="
    "-DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}"
    "-DOPENMX_KOKKOS_SOURCE_DIR:PATH=${kokkos_SOURCE_DIR}"
    "-DOPENMX_CORE_HOST_SIMD:BOOL=${OPENMX_CORE_HOST_SIMD}"
    "-DOPENMX_CORE_HOST_SVE:BOOL=${OPENMX_CORE_HOST_SVE}"
    "-DOPENMX_HOST_SIMD_TUNE:STRING=${OPENMX_HOST_SIMD_TUNE}"
    "-DBUILD_TESTING:BOOL=${BUILD_TESTING}"
    "-DOPENMX_CORE_SANITIZERS:BOOL=${OPENMX_CORE_SANITIZERS}")
foreach(variable CMAKE_TOOLCHAIN_FILE CMAKE_SYSROOT CMAKE_CXX_COMPILER_TARGET
    CMAKE_OSX_ARCHITECTURES CMAKE_OSX_SYSROOT CMAKE_OSX_DEPLOYMENT_TARGET)
  if(DEFINED ${variable})
    list(APPEND _host_cmake_args "-D${variable}=${${variable}}")
  endif()
endforeach()
# Follow the parent build limit, including standalone core builds.
set(_host_default_jobs "${OPENMX_BUILD_JOBS}")
if(NOT _host_default_jobs)
  set(_host_default_jobs "$ENV{CMAKE_BUILD_PARALLEL_LEVEL}")
endif()
if(NOT _host_default_jobs)
  set(_host_default_jobs 2)
endif()
set(OPENMX_HOST_SIMD_JOBS "${_host_default_jobs}" CACHE STRING "Parallel host SIMD compiler processes")
if(NOT OPENMX_HOST_SIMD_JOBS MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "OPENMX_HOST_SIMD_JOBS must be a positive integer")
endif()
# The isolated subbuild has its own depfiles. Invalidate the outer stamp
# only on changes to inputs that can affect that build.
file(GLOB_RECURSE _host_inputs CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/host_simd/*"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/host_*"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/../modules/*/include/*.h"
  "${kokkos_SOURCE_DIR}/simd/src/*" "${kokkos_SOURCE_DIR}/core/src/*")
ExternalProject_Add(openmx_host_simd_build
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/host_simd"
    BINARY_DIR "${_host_build}"
    CMAKE_ARGS ${_host_cmake_args}
    BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --config $<CONFIG> --parallel "${OPENMX_HOST_SIMD_JOBS}"
    BUILD_BYPRODUCTS "${_host_library}"
    INSTALL_COMMAND "")
ExternalProject_Add_Step(openmx_host_simd_build host_inputs
    DEPENDEES configure DEPENDERS build DEPENDS ${_host_inputs}
    COMMENT "Checking host SIMD inputs")
add_library(openmx_host_simd SHARED IMPORTED GLOBAL)
set_target_properties(openmx_host_simd PROPERTIES IMPORTED_LOCATION "${_host_library}")
add_dependencies(openmx_host_simd openmx_host_simd_build)
target_link_libraries(openmx_core PRIVATE openmx_host_simd)
if(APPLE)
  # The isolated project writes its dylib below the Core build directory.
  # Darwin does not infer that runpath from the imported target's location.
  set_property(TARGET openmx_core APPEND PROPERTY BUILD_RPATH
    "@loader_path/host-simd/lib" "@loader_path")
  set_property(TARGET openmx_core APPEND PROPERTY INSTALL_RPATH "@loader_path")
else()
  set_property(TARGET openmx_core APPEND PROPERTY BUILD_RPATH "$ORIGIN")
  set_property(TARGET openmx_core APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
endif()
install(FILES "${_host_library}" DESTINATION lib)
if(BUILD_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  add_test(NAME core-host-sve-abi COMMAND "${_host_build}/openmx_sve_abi_tests")
  set_tests_properties(core-host-sve-abi PROPERTIES LABELS "unit;core;host-simd" TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()
