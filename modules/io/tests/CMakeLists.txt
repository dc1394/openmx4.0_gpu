# The frozen Inputtools.c of OpenMX 4.0 is the behavioural reference; it is
# compiled as is (its warnings are its own).
add_executable(openmx_io_tests test_keyword_file.cpp fixtures/Inputtools.c)
set_source_files_properties(fixtures/Inputtools.c PROPERTIES COMPILE_OPTIONS
  "$<$<C_COMPILER_ID:GNU,Clang,AppleClang,IntelLLVM>:-w>")
target_include_directories(openmx_io_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/legacy_include")
target_link_libraries(openmx_io_tests PRIVATE OpenMX::io)
foreach(_case legacy semantics invalid species atoms settings scf-overrides)
  add_test(NAME io-${_case} COMMAND openmx_io_tests ${_case})
  set_tests_properties(io-${_case} PROPERTIES LABELS "unit;io" TIMEOUT 60)
endforeach()

add_executable(openmx_io_basis_spec_tests test_basis_spec.cpp)
target_link_libraries(openmx_io_basis_spec_tests PRIVATE OpenMX::io)
add_test(NAME io-basis-spec COMMAND openmx_io_basis_spec_tests)
set_tests_properties(io-basis-spec PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_executable(openmx_io_nc_tests test_nc_initialization.cpp)
target_link_libraries(openmx_io_nc_tests PRIVATE OpenMX::io)
add_test(NAME io-nc-initialization COMMAND openmx_io_nc_tests)
set_tests_properties(io-nc-initialization PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_executable(openmx_io_c_tests test_c.c)
target_link_libraries(openmx_io_c_tests PRIVATE OpenMX::io)
set_target_properties(openmx_io_c_tests PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME io-c-api COMMAND openmx_io_c_tests)
set_tests_properties(io-c-api PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_test(NAME io-package-consumer COMMAND "${CMAKE_COMMAND}"
  "-DIO_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/.."
  "-DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/package-consumer"
  "-DCXX=${CMAKE_CXX_COMPILER}" "-DCC=${CMAKE_C_COMPILER}"
  -P "${CMAKE_CURRENT_SOURCE_DIR}/package_consumer.cmake")
set_tests_properties(io-package-consumer PROPERTIES LABELS "integration;io" TIMEOUT 600)

add_executable(openmx_io_geometry_tests test_geometry_restart.cpp)
target_link_libraries(openmx_io_geometry_tests PRIVATE OpenMX::io)
add_test(NAME io-geometry-restart COMMAND openmx_io_geometry_tests)
set_tests_properties(io-geometry-restart PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_executable(openmx_io_npt_tests test_npt_energy.cpp)
target_link_libraries(openmx_io_npt_tests PRIVATE OpenMX::io)
add_test(NAME io-npt-energy COMMAND openmx_io_npt_tests)
set_tests_properties(io-npt-energy PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_executable(openmx_io_md_schedule_tests test_md_schedule.cpp)
target_link_libraries(openmx_io_md_schedule_tests PRIVATE OpenMX::io)
add_test(NAME io-md-schedule COMMAND openmx_io_md_schedule_tests)
set_tests_properties(io-md-schedule PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_executable(openmx_io_optimization_tests test_optimization.cpp)
target_link_libraries(openmx_io_optimization_tests PRIVATE OpenMX::io)
add_test(NAME io-optimization COMMAND openmx_io_optimization_tests)
set_tests_properties(io-optimization PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_executable(openmx_io_wannier_tests test_wannier.cpp)
target_link_libraries(openmx_io_wannier_tests PRIVATE OpenMX::io)
add_test(NAME io-wannier COMMAND openmx_io_wannier_tests)
set_tests_properties(io-wannier PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_executable(openmx_io_dispersion_tests test_dispersion.cpp)
target_link_libraries(openmx_io_dispersion_tests PRIVATE OpenMX::io)
add_test(NAME io-dispersion COMMAND openmx_io_dispersion_tests)
set_tests_properties(io-dispersion PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_executable(openmx_io_unfolding_tests test_unfolding.cpp)
target_link_libraries(openmx_io_unfolding_tests PRIVATE OpenMX::io)
add_test(NAME io-unfolding COMMAND openmx_io_unfolding_tests)
set_tests_properties(io-unfolding PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_executable(openmx_io_unfolding_output_tests test_unfolding_output.cpp)
target_link_libraries(openmx_io_unfolding_output_tests PRIVATE OpenMX::io)
foreach(_case ordered spin missing blocked invalid)
  add_test(NAME io-unfolding-output-${_case} COMMAND openmx_io_unfolding_output_tests ${_case})
  set_tests_properties(io-unfolding-output-${_case} PROPERTIES LABELS "unit;io" TIMEOUT 30)
endforeach()

add_executable(openmx_io_optical_tests test_optical.cpp)
target_link_libraries(openmx_io_optical_tests PRIVATE OpenMX::io)
add_test(NAME io-optical-input COMMAND openmx_io_optical_tests)
set_tests_properties(io-optical-input PROPERTIES LABELS "unit;io" TIMEOUT 30)

add_executable(openmx_io_optical_output_tests test_optical_output.cpp)
target_link_libraries(openmx_io_optical_output_tests PRIVATE OpenMX::io)
foreach(_case layout blocked existing invalid grid producer)
  add_test(NAME io-optical-output-${_case} COMMAND openmx_io_optical_output_tests ${_case})
  set_tests_properties(io-optical-output-${_case} PROPERTIES LABELS "unit;io" TIMEOUT 30)
endforeach()

add_executable(openmx_io_example_tests test_examples.cpp)
target_link_libraries(openmx_io_example_tests PRIVATE OpenMX::io)
foreach(_case commands ordinary specialized optical)
  add_test(NAME io-examples-${_case} COMMAND openmx_io_example_tests ${_case})
  set_tests_properties(io-examples-${_case} PROPERTIES LABELS "unit;io" TIMEOUT 30)
endforeach()

add_executable(openmx_io_run_log_tests test_run_log.cpp)
target_link_libraries(openmx_io_run_log_tests PRIVATE OpenMX::io)
add_test(NAME io-run-log COMMAND openmx_io_run_log_tests)
set_tests_properties(io-run-log PROPERTIES LABELS "unit;io" TIMEOUT 30)
