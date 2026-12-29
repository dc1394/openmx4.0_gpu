cmake_minimum_required(VERSION 3.25.2)
project(OpenMXScf VERSION 0.1.0 LANGUAGES C CXX)

# This directory can be copied and built on its own. Do not reach into core/,
# source/, or the application's SDK/dependency discovery from this package.
include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(openmx_scf STATIC src/poles.cpp src/chemical.cpp src/charge.cpp src/adaptive.cpp
  src/autopath.cpp src/nc_density.cpp src/nc_prediction.cpp src/accuracy.cpp
  src/orbital_response.cpp src/scf_policy.cpp)
add_library(OpenMX::scf ALIAS openmx_scf)
set_target_properties(openmx_scf PROPERTIES
  EXPORT_NAME scf POSITION_INDEPENDENT_CODE ON CXX_EXTENSIONS OFF)
target_compile_features(openmx_scf PUBLIC cxx_std_20)
target_include_directories(openmx_scf PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_options(openmx_scf PRIVATE
  "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>"
  "$<$<CXX_COMPILER_ID:IntelLLVM>:-Wall;-Wextra>"
  "$<$<CXX_COMPILER_ID:MSVC>:/W4>")
# Match the accumulation order of the host restart path near the rank cutoff.
set_property(SOURCE src/charge.cpp APPEND PROPERTY COMPILE_OPTIONS
  "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>"
  "$<$<CXX_COMPILER_ID:IntelLLVM>:-fp-model=precise;-ffp-contract=off>")
option(OPENMX_SCF_SANITIZERS "Instrument the scf library and its tests" OFF)
if(OPENMX_SCF_SANITIZERS OR OPENMX_CORE_SANITIZERS)
  target_compile_options(openmx_scf PUBLIC
    -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(openmx_scf PUBLIC -fsanitize=address,undefined)
endif()

install(TARGETS openmx_scf EXPORT OpenMXScfTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/OpenMXScf)
set(_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/OpenMXScf")
configure_package_config_file(cmake/OpenMXScfConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/OpenMXScfConfig.cmake"
  INSTALL_DESTINATION "${_package_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/OpenMXScfConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
install(EXPORT OpenMXScfTargets NAMESPACE OpenMX:: DESTINATION "${_package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/OpenMXScfConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/OpenMXScfConfigVersion.cmake" DESTINATION "${_package_dir}")

option(OPENMX_SCF_BUILD_TESTING "Build the independent scf tests" ${BUILD_TESTING})
if(BUILD_TESTING AND OPENMX_SCF_BUILD_TESTING)
  add_subdirectory(tests)
endif()
