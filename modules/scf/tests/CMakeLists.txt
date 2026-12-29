add_executable(openmx_scf_tests test_scf.cpp)
target_link_libraries(openmx_scf_tests PRIVATE OpenMX::scf)
foreach(_case contours solver-errors jobs chemical mixing gram)
  add_test(NAME scf-${_case} COMMAND openmx_scf_tests ${_case})
  set_tests_properties(scf-${_case} PROPERTIES LABELS "unit;scf" TIMEOUT 30)
endforeach()

add_executable(openmx_scf_c_tests test_c.c)
target_link_libraries(openmx_scf_c_tests PRIVATE OpenMX::scf)
set_target_properties(openmx_scf_c_tests PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME scf-c-api COMMAND openmx_scf_c_tests)
set_tests_properties(scf-c-api PROPERTIES LABELS "unit;scf" TIMEOUT 30)

add_executable(openmx_scf_policy_tests test_scf_policy.cpp)
target_link_libraries(openmx_scf_policy_tests PRIVATE OpenMX::scf)
add_test(NAME scf-grid-basis-policy COMMAND openmx_scf_policy_tests)
set_tests_properties(scf-grid-basis-policy PROPERTIES LABELS "unit;scf" TIMEOUT 30)

# The library has no LAPACK link dependency. CI also checks a real LP64 service.
option(OPENMX_SCF_TEST_LAPACK "Test the DSYGV adapter with an LP64 LAPACK library" OFF)
if(OPENMX_SCF_TEST_LAPACK)
  set(BLA_SIZEOF_INTEGER 4)
  find_package(LAPACK REQUIRED)
  add_executable(openmx_scf_lapack_tests test_lapack.cpp)
  target_link_libraries(openmx_scf_lapack_tests PRIVATE OpenMX::scf LAPACK::LAPACK)
  add_test(NAME scf-lapack COMMAND openmx_scf_lapack_tests)
  set_tests_properties(scf-lapack PROPERTIES LABELS "integration;scf" TIMEOUT 60
    ENVIRONMENT "OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")
  add_executable(openmx_scf_metal_tests test_metal.cpp)
  target_link_libraries(openmx_scf_metal_tests PRIVATE OpenMX::scf LAPACK::LAPACK)
  add_test(NAME scf-adaptive-metal COMMAND openmx_scf_metal_tests)
  add_test(NAME scf-adaptive-methods COMMAND openmx_scf_metal_tests --compare)
  set_tests_properties(scf-adaptive-metal scf-adaptive-methods PROPERTIES LABELS "integration;scf" TIMEOUT 240
    ENVIRONMENT "OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1;OMP_NUM_THREADS=1")
endif()

add_test(NAME scf-package-consumer COMMAND "${CMAKE_COMMAND}"
  "-DSCF_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/.."
  "-DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/package-consumer"
  "-DCXX=${CMAKE_CXX_COMPILER}" "-DCC=${CMAKE_C_COMPILER}"
  -P "${CMAKE_CURRENT_SOURCE_DIR}/package_consumer.cmake")
set_tests_properties(scf-package-consumer PROPERTIES LABELS "integration;scf" TIMEOUT 600)

add_executable(openmx_scf_nc_prediction_tests test_nc_prediction.cpp)
target_link_libraries(openmx_scf_nc_prediction_tests PRIVATE OpenMX::scf)
add_test(NAME scf-nc-prediction COMMAND openmx_scf_nc_prediction_tests)
set_tests_properties(scf-nc-prediction PROPERTIES LABELS "unit;scf" TIMEOUT 30)

add_executable(openmx_scf_difference_tests test_difference_history.cpp)
target_link_libraries(openmx_scf_difference_tests PRIVATE OpenMX::scf)
add_test(NAME scf-difference-history COMMAND openmx_scf_difference_tests)
set_tests_properties(scf-difference-history PROPERTIES LABELS "unit;scf" TIMEOUT 30)

add_executable(openmx_scf_charge_tests test_charge.cpp)
target_link_libraries(openmx_scf_charge_tests PRIVATE OpenMX::scf)
foreach(_case fit safeguards errors)
  add_test(NAME scf-charge-${_case} COMMAND openmx_scf_charge_tests ${_case})
  set_tests_properties(scf-charge-${_case} PROPERTIES LABELS "unit;scf" TIMEOUT 30)
endforeach()

add_executable(openmx_scf_autopath_tests test_autopath.cpp)
target_link_libraries(openmx_scf_autopath_tests PRIVATE OpenMX::scf)
foreach(_case windows invalid spectrum widths)
  add_test(NAME scf-autopath-${_case} COMMAND openmx_scf_autopath_tests ${_case})
  set_tests_properties(scf-autopath-${_case} PROPERTIES LABELS "unit;scf" TIMEOUT 30)
endforeach()

add_executable(openmx_scf_adaptive_tests test_adaptive.cpp)
target_link_libraries(openmx_scf_adaptive_tests PRIVATE OpenMX::scf)
foreach(_case response screening spin split sensitivity orbital interval scheduling safeguards occupations density-oracle inspection projection confirmation)
  add_test(NAME scf-adaptive-${_case} COMMAND openmx_scf_adaptive_tests ${_case})
  set_tests_properties(scf-adaptive-${_case} PROPERTIES LABELS "unit;scf" TIMEOUT 30)
endforeach()
