# Exercise the public boundary with no source/build tree available at the
# original location. A copied module must build without the rest of OpenMX.
function(run)
  execute_process(COMMAND ${ARGV} RESULT_VARIABLE status
    OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT status STREQUAL "0")
    message(FATAL_ERROR "${ARGV}\n${output}\n${error}")
  endif()
endfunction()

file(REMOVE_RECURSE "${TEST_ROOT}")
file(MAKE_DIRECTORY "${TEST_ROOT}")
# A caller can configure into modules/scf/build. Copy only build inputs so
# the nested build cannot copy its own output or the parent's CMake cache.
file(COPY "${SCF_SOURCE}/CMakeLists.txt" "${SCF_SOURCE}/LICENSE"
          "${SCF_SOURCE}/cmake" "${SCF_SOURCE}/include" "${SCF_SOURCE}/src"
     DESTINATION "${TEST_ROOT}/source")
run("${CMAKE_COMMAND}" -S "${TEST_ROOT}/source" -B "${TEST_ROOT}/build"
  "-DCMAKE_CXX_COMPILER=${CXX}" "-DCMAKE_C_COMPILER=${CC}" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
  "-DCMAKE_INSTALL_PREFIX=${TEST_ROOT}/prefix" -DCMAKE_INSTALL_LIBDIR=lib)
run("${CMAKE_COMMAND}" --build "${TEST_ROOT}/build" --config Release --parallel 2)
run("${CMAKE_COMMAND}" --install "${TEST_ROOT}/build" --config Release)
file(RENAME "${TEST_ROOT}/prefix" "${TEST_ROOT}/relocated")
file(RENAME "${TEST_ROOT}/source" "${TEST_ROOT}/hidden-source")
file(RENAME "${TEST_ROOT}/build" "${TEST_ROOT}/hidden-build")

file(COPY "${SCF_SOURCE}/examples/poles/" DESTINATION "${TEST_ROOT}/consumer")
file(COPY "${SCF_SOURCE}/tests/test_c.c" DESTINATION "${TEST_ROOT}/consumer")
run("${CMAKE_COMMAND}" -S "${TEST_ROOT}/consumer" -B "${TEST_ROOT}/consumer-build"
  "-DCMAKE_CXX_COMPILER=${CXX}" "-DCMAKE_C_COMPILER=${CC}" -DCMAKE_BUILD_TYPE=Release
  "-DCMAKE_PREFIX_PATH=${TEST_ROOT}/relocated" -DOPENMX_SCF_EXAMPLE_C_TEST=ON)
run("${CMAKE_COMMAND}" --build "${TEST_ROOT}/consumer-build" --config Release --parallel 2)
file(MAKE_DIRECTORY "${TEST_ROOT}/consumer-run")
run("${CMAKE_COMMAND}" -E chdir "${TEST_ROOT}/consumer-run" "${TEST_ROOT}/consumer-build/poles_example")
run("${CMAKE_COMMAND}" -E chdir "${TEST_ROOT}/consumer-run" "${TEST_ROOT}/consumer-build/c_consumer")
