# Native two-stage ELPA from the OpenMX source distribution.
set(elpa_src "${root}/desktop/third_party/elpa-2018.05.001")
set(units
  mod_precision elpa_utilities elpa1_compute_real elpa1_compute_complex
  elpa2_determine_workload mod_redist_band_real mod_redist_band_complex
  mod_pack_unpack_cpu_real mod_pack_unpack_cpu_complex real complex
  mod_single_hh_trafo_real mod_compute_hh_trafo_real mod_compute_hh_trafo_complex
  elpa2_compute_real elpa2_compute_complex
  elpa_solve_evp_real_2stage_double_impl elpa_solve_evp_complex_2stage_double_impl)
foreach(unit IN LISTS units)
  list(APPEND sources "${elpa_src}/${unit}.F90")
endforeach()
if(MINGW)
  list(APPEND sources aligned_mem_windows.F90)
else()
  list(APPEND sources "${elpa_src}/aligned_mem.F90")
endif()
add_library(openmx_elpa2 SHARED ${sources})
set_target_properties(openmx_elpa2 PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
# The OpenMX ABI wrappers also handle the BLACS grid and optional ScaLAPACK.
# Give the two underlying Fortran procedures distinct link names.
target_compile_definitions(openmx_elpa2 PRIVATE elpa_solve_evp_=desktop_elpa_)
target_compile_options(openmx_elpa2 PRIVATE -ffree-line-length-none -fallow-argument-mismatch)
target_include_directories(openmx_elpa2 PRIVATE "${elpa_src}" "${mpi_inc}")
target_link_libraries(openmx_elpa2 PRIVATE OpenMP::OpenMP_Fortran "${scalapack_lib}"
  "${blas_lib}" ${mpi_fortran} ${mpi_lib})
