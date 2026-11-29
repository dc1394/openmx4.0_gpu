cmake_minimum_required(VERSION 3.25.2)
project(OpenMXWindowsCoreProbe LANGUAGES CXX)
if(NOT WIN32)
  message(FATAL_ERROR "This probe checks the native Windows core build")
endif()
# Probe the real shared core; no SCF calculation or placeholder solver.
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(OPENMX_CORE_BACKEND SERIAL CACHE STRING "" FORCE)
set(OPENMX_CORE_HOST_SIMD OFF CACHE BOOL "" FORCE)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../../core"
                 "${CMAKE_CURRENT_BINARY_DIR}/core")
add_executable(native_numerical_probe numerical_probe.cpp)
target_link_libraries(native_numerical_probe PRIVATE OpenMX::core)
add_custom_command(TARGET native_numerical_probe POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    $<TARGET_FILE:openmx_core> $<TARGET_FILE_DIR:native_numerical_probe>
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    $<TARGET_FILE:openmx_host_simd> $<TARGET_FILE_DIR:native_numerical_probe>)
enable_testing()
add_test(NAME windows-core-cabi-numerics COMMAND native_numerical_probe)
set_tests_properties(windows-core-cabi-numerics PROPERTIES TIMEOUT 30)
