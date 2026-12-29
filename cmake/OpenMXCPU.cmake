# Full CPU application. The numerical sources and calculation owners are the
# same as the GPU application; no CUDA/HIP compiler, header or library is used.
find_package(OpenMP REQUIRED COMPONENTS C CXX)
find_path(OPENMX_CPU_FFTW_INCLUDE_DIR fftw3.h PATH_SUFFIXES include include/fftw REQUIRED)
find_library(OPENMX_CPU_FFTW_LIBRARY NAMES fftw3 REQUIRED)
if(NOT OPENMX_BUILD_JOBS MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "OPENMX_BUILD_JOBS must be a positive integer")
endif()
if(OPENMX_MAKE_OPTIONS)
  message(FATAL_ERROR "CPU builds use CMake directly; use CMAKE_C_FLAGS/CMAKE_CXX_FLAGS and OPENMX_CPU_* options instead of OPENMX_MAKE_OPTIONS")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/OpenMXCPULinalg.cmake")
set(OPENMX_CPU_SCALAPACK_BLOCK_SIZE "128" CACHE STRING
    "Initial CPU ScaLAPACK block size; OpenMX reduces it for small matrices")
if(NOT OPENMX_CPU_SCALAPACK_BLOCK_SIZE MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "OPENMX_CPU_SCALAPACK_BLOCK_SIZE must be a positive integer")
endif()

# The very same bundled modern ELPA release as CUDA/HIP, configured without
# device kernels or COSMA. An existing matching CPU installation is optional.
set(OPENMX_CPU_ELPA_ROOT "" CACHE PATH "Existing CPU ELPA 2026.02.002 prefix; empty builds the bundled release")
set(_cpu_backend "${CMAKE_SOURCE_DIR}/source/backends/cpu")
if(OPENMX_CPU_ELPA_ROOT)
  find_path(OPENMX_CPU_ELPA_INCLUDE_DIR elpa/elpa.h
    PATHS "${OPENMX_CPU_ELPA_ROOT}/include/elpa_openmp-2026.02.002" "${OPENMX_CPU_ELPA_ROOT}/include/elpa-2026.02.002" NO_DEFAULT_PATH REQUIRED)
  find_library(OPENMX_CPU_ELPA_LIBRARY NAMES elpa_openmp elpa
    PATHS "${OPENMX_CPU_ELPA_ROOT}/lib" "${OPENMX_CPU_ELPA_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
else()
  include(ExternalProject)
  find_program(OPENMX_AUTOTOOLS_MAKE NAMES gmake make REQUIRED)
  set(_cpu_elpa_prefix "${CMAKE_BINARY_DIR}/cpu-elpa")
  set(OPENMX_CPU_ELPA_INCLUDE_DIR "${_cpu_elpa_prefix}/include/elpa_openmp-2026.02.002")
  set(OPENMX_CPU_ELPA_LIBRARY "${_cpu_elpa_prefix}/lib/libelpa_openmp.a")
  # Libtool hoists absolute library filenames before libelpa.a, which breaks
  # --as-needed and static BLAS links. Keep libraries as ordered -l
  # arguments for the configure probes and ELPA's own helper programs.
  set(_cpu_elpa_libraries)
  # A static ScaLAPACK/ELPA can contain icx C objects while the Fortran
  # linker is gfortran. Carry C's compiler runtime into Autoconf's probes
  # and library links as CMake does for mixed-language executables.
  set(_cpu_elpa_c_runtime)
  foreach(library IN LISTS CMAKE_C_IMPLICIT_LINK_LIBRARIES)
    if(NOT library IN_LIST CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES)
      unset(_cpu_runtime_library)
      find_library(_cpu_runtime_library NAMES "${library}"
        PATHS ${CMAKE_C_IMPLICIT_LINK_DIRECTORIES} NO_DEFAULT_PATH NO_CACHE)
      if(_cpu_runtime_library)
        list(APPEND _cpu_elpa_c_runtime "${_cpu_runtime_library}")
      endif()
    endif()
  endforeach()
  foreach(library IN LISTS OPENMX_CPU_LINALG_LIBRARIES _cpu_elpa_c_runtime)
    if(IS_ABSOLUTE "${library}")
      get_filename_component(directory "${library}" DIRECTORY)
      get_filename_component(filename "${library}" NAME)
      if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
        list(APPEND _cpu_elpa_libraries "-L${directory}" "-l:${filename}")
      else()
        string(REGEX REPLACE "^lib|\\.(a|dylib|so(\\..*)?)$" "" name "${filename}")
        list(APPEND _cpu_elpa_libraries "-L${directory}" "-l${name}")
      endif()
    elseif(library MATCHES "^-")
      list(APPEND _cpu_elpa_libraries "${library}")
    else()
      list(APPEND _cpu_elpa_libraries "-l${library}")
    endif()
  endforeach()
  string(JOIN " " _cpu_linalg_flags ${_cpu_elpa_libraries})
  set(_cpu_dependency_dirs ${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES})
  foreach(library IN LISTS OPENMX_CPU_LINALG_LIBRARIES MPI_C_LIBRARIES MPI_Fortran_LIBRARIES _cpu_elpa_c_runtime)
    if(IS_ABSOLUTE "${library}")
      get_filename_component(directory "${library}" DIRECTORY)
      list(APPEND _cpu_dependency_dirs "${directory}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _cpu_dependency_dirs)
  string(JOIN ":" _cpu_dependency_path ${_cpu_dependency_dirs})
  # ELPA's 2-stage CPU kernels: auto enables the x86 SIMD kernels the build
  # host can run (SSE/AVX/AVX2/AVX-512 from /proc/cpuinfo, with the matching
  # -m flags for the C kernels), like the host SIMD library's ISA variants;
  # generic keeps the portable kernels only. The generic kernels are always
  # built and the application selects the kernel at run time
  # (source/openmx_elpa_cpu.c, overridable with ELPA_DEFAULT_*_kernel).
  set(OPENMX_CPU_ELPA_KERNELS "auto" CACHE STRING
      "ELPA 2-stage CPU kernels: auto (host x86 SIMD), generic, or sve256 (AArch64)")
  set_property(CACHE OPENMX_CPU_ELPA_KERNELS PROPERTY STRINGS auto generic sve256)
  if(NOT OPENMX_CPU_ELPA_KERNELS MATCHES "^(auto|generic|sve256)$")
    message(FATAL_ERROR "OPENMX_CPU_ELPA_KERNELS must be auto, generic, or sve256")
  endif()
  set(_cpu_elpa_kernel_options --enable-generic-kernels --disable-sse-assembly-kernels)
  set(_cpu_elpa_simd_flags "")
  set(_cpu_elpa_cpu_flags "")
  if(OPENMX_CPU_ELPA_KERNELS STREQUAL "auto" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i686"
     AND EXISTS "/proc/cpuinfo")
    file(READ "/proc/cpuinfo" _cpu_elpa_cpuinfo LIMIT 65536)
    string(REGEX MATCH "flags[^\n]*" _cpu_elpa_cpu_flags "${_cpu_elpa_cpuinfo}")
  endif()
  if(_cpu_elpa_cpu_flags MATCHES "[ \t]avx2([ \t]|$)" AND _cpu_elpa_cpu_flags MATCHES "[ \t]fma([ \t]|$)")
    list(APPEND _cpu_elpa_kernel_options --enable-sse-kernels --enable-avx-kernels --enable-avx2-kernels)
    set(_cpu_elpa_simd_flags " -msse4.2 -mavx -mfma -mavx2")
    if(_cpu_elpa_cpu_flags MATCHES "[ \t]avx512f([ \t]|$)" AND _cpu_elpa_cpu_flags MATCHES "[ \t]avx512dq([ \t]|$)"
       AND _cpu_elpa_cpu_flags MATCHES "[ \t]avx512bw([ \t]|$)" AND _cpu_elpa_cpu_flags MATCHES "[ \t]avx512vl([ \t]|$)")
      list(APPEND _cpu_elpa_kernel_options --enable-avx512-kernels)
      string(APPEND _cpu_elpa_simd_flags " -mavx512f -mavx512cd -mavx512dq -mavx512bw -mavx512vl")
    else()
      list(APPEND _cpu_elpa_kernel_options --disable-avx512-kernels)
    endif()
  else()
    list(APPEND _cpu_elpa_kernel_options --disable-sse-kernels --disable-avx-kernels
         --disable-avx2-kernels --disable-avx512-kernels)
  endif()
  if(OPENMX_CPU_ELPA_KERNELS STREQUAL "sve256")
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
      message(FATAL_ERROR "ELPA sve256 kernels require Linux AArch64")
    endif()
    list(APPEND _cpu_elpa_kernel_options --enable-neon-arch64-kernels --enable-sve256-kernels)
    string(APPEND _cpu_elpa_simd_flags " -march=armv8-a+sve -msve-vector-bits=256")
  endif()
  # ELPA's OpenMP configure runs an MPI program directly to check the thread
  # level. Sites that set I_MPI_PMI_LIBRARY to Slurm's PMI2 for srun make
  # that singleton abort in PMI2_Job_GetId, so the check reports no threading.
  set(_cpu_elpa_env "${CMAKE_COMMAND}" -E env --unset=I_MPI_PMI_LIBRARY
    "CC=${MPI_C_COMPILER}" "CXX=${MPI_CXX_COMPILER}" "FC=${MPI_Fortran_COMPILER}"
    "OMPI_CC=${CMAKE_C_COMPILER}" "OMPI_CXX=${CMAKE_CXX_COMPILER}" "OMPI_FC=${CMAKE_Fortran_COMPILER}"
    "MPICH_CC=${CMAKE_C_COMPILER}" "MPICH_CXX=${CMAKE_CXX_COMPILER}" "MPICH_FC=${CMAKE_Fortran_COMPILER}"
    "I_MPI_CC=${CMAKE_C_COMPILER}" "I_MPI_CXX=${CMAKE_CXX_COMPILER}" "I_MPI_F90=${CMAKE_Fortran_COMPILER}"
    # -O2 like the gpusolver2 script: the C SIMD kernels compiled by gcc 14
    # with -O3 returned wrong eigenvectors from every SSE/AVX/AVX2/AVX-512
    # kernel (identical wrong results, correct eigenvalues) while the generic
    # Fortran kernel was right, and the Fortran side at -O3 was not involved;
    # tests/cpu_numerics.c checks the vectors since then.
    # Preserve explicit architecture/tuning flags for the C kernels too.
    # Keep -O2 after the user's flags for the kernel correctness constraint.
    "CFLAGS=${CMAKE_C_FLAGS} -O2 -fPIC${_cpu_elpa_simd_flags}"
    "CXXFLAGS=${CMAKE_CXX_FLAGS} -O2 -fPIC${_cpu_elpa_simd_flags}"
    # Keep the common Fortran code portable: GCC 14 with Neoverse V1/SVE256
    # flags failed the n=257 complex ELPA2 eigenpair check, even with generic
    # backtransform kernels. The explicit SVE C kernels pass with -O2 Fortran.
    "FCFLAGS=-O2 -fPIC" "CPPFLAGS=" "LDFLAGS="
    "LIBS=${_cpu_linalg_flags}" "CPATH=" "C_INCLUDE_PATH=" "CPLUS_INCLUDE_PATH="
    "LD_LIBRARY_PATH=${_cpu_dependency_path}")
  set(_cpu_elpa_options)
  if(NOT MPI_Fortran_HAVE_F90_MODULE)
    list(APPEND _cpu_elpa_options --disable-mpi-module)
  endif()
  set(_cpu_elpa_dependencies)
  if(TARGET openmx_cpu_scalapack_build)
    list(APPEND _cpu_elpa_dependencies openmx_cpu_scalapack_build)
  endif()
  ExternalProject_Add(openmx_cpu_elpa_build
    URL "${CMAKE_SOURCE_DIR}/source/third_party/dist/elpa-new_release_2026_02_002.zip"
    URL_HASH SHA256=14c05257b2d10a80c7c825eca278c4787ef34bd7c8a6343c2fd4686ad56f22d5
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    UPDATE_COMMAND ""
    PATCH_COMMAND ${_cpu_elpa_env} sh <SOURCE_DIR>/autogen.sh
    CONFIGURE_COMMAND ${_cpu_elpa_env} <SOURCE_DIR>/configure
      --prefix=${_cpu_elpa_prefix} --enable-openmp --disable-shared --enable-static --with-pic
      --disable-nvidia-gpu-kernels --disable-amd-gpu-kernels --disable-intel-gpu-sycl-kernels
      ${_cpu_elpa_kernel_options}
      --with-test-programs=no
      --disable-c-tests --disable-cpp-tests --disable-fortran-tests --disable-Fortran-tests
      ${_cpu_elpa_options}
    # Upstream's unconditional libelpatest has missing inter-library module
    # dependencies. Finish the public/private ELPA modules before make all.
    BUILD_COMMAND ${_cpu_elpa_env} "${OPENMX_AUTOTOOLS_MAKE}" -j${OPENMX_BUILD_JOBS} libelpa_openmp.la
      COMMAND ${_cpu_elpa_env} "${OPENMX_AUTOTOOLS_MAKE}" -j${OPENMX_BUILD_JOBS}
    INSTALL_COMMAND ${_cpu_elpa_env} "${OPENMX_AUTOTOOLS_MAKE}" install
    BUILD_BYPRODUCTS "${OPENMX_CPU_ELPA_LIBRARY}" DEPENDS ${_cpu_elpa_dependencies})
endif()

# Keep one authoritative list of application translation units. Native GPU
# kernels have a CPU-only adapter that declines before publishing any output.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/source/application_sources.json")
set(_cpu_adapter "${CMAKE_BINARY_DIR}/cpu-accelerator.cpp")
set(_cpu_manifest "${CMAKE_BINARY_DIR}/cpu-sources.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/tools/prepare_cpu_adapter.py")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/prepare_cpu_adapter.py"
  --output "${_cpu_adapter}" --manifest "${_cpu_manifest}" --source-root "${CMAKE_SOURCE_DIR}/source"
  COMMAND_ERROR_IS_FATAL ANY)
file(READ "${_cpu_manifest}" _cpu_manifest_json)
set(_cpu_sources)
set(_cpu_kernels)
foreach(kind sources kernels)
  string(JSON count LENGTH "${_cpu_manifest_json}" ${kind})
  math(EXPR last "${count}-1")
  foreach(index RANGE 0 ${last})
    string(JSON path GET "${_cpu_manifest_json}" ${kind} ${index})
    list(APPEND _cpu_${kind} "${path}")
  endforeach()
endforeach()
list(LENGTH _cpu_sources _cpu_source_count)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_cpu_kernels})
set(_cpu_objects ${_cpu_sources} "${_cpu_adapter}" "${_cpu_backend}/device.c" "${_cpu_backend}/fortran_runtime.f90")
if(BUILD_TESTING)
  add_executable(openmx_autopath_mpi "${CMAKE_SOURCE_DIR}/tests/scf_autopath_mpi.c")
  target_include_directories(openmx_autopath_mpi PRIVATE "${CMAKE_SOURCE_DIR}/source" "${CMAKE_SOURCE_DIR}/core/include")
  target_link_libraries(openmx_autopath_mpi PRIVATE OpenMX::scf MPI::MPI_C OpenMP::OpenMP_C m)
  set_target_properties(openmx_autopath_mpi PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME cpu-scf-autopath-mpi COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 2
    ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:openmx_autopath_mpi>" ${MPIEXEC_POSTFLAGS})
  set_tests_properties(cpu-scf-autopath-mpi PROPERTIES LABELS "integration;cpu;mpi;scf"
    PROCESSORS 2 TIMEOUT 60 ENVIRONMENT "OMP_NUM_THREADS=1")
endif()

if(OPENMX_BUILD_API)
  list(REMOVE_ITEM _cpu_objects "${CMAKE_SOURCE_DIR}/source/openmx.c")
  add_library(openmx_api STATIC ${_cpu_objects} "${CMAKE_SOURCE_DIR}/source/openmx_api.c")
  set_target_properties(openmx_api PROPERTIES POSITION_INDEPENDENT_CODE ON)
  set(_cpu_target openmx_api)
  add_executable(openmx_cpu_application "${CMAKE_SOURCE_DIR}/source/openmx.c")
  set_target_properties(openmx_cpu_application PROPERTIES LINKER_LANGUAGE CXX)
  target_link_libraries(openmx_cpu_application PRIVATE openmx_api)
else()
  add_executable(openmx_cpu_application ${_cpu_objects})
  set(_cpu_target openmx_cpu_application)
endif()
set_target_properties(${_cpu_target} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON LINKER_LANGUAGE CXX)
target_compile_definitions(${_cpu_target} PUBLIC OPENMX_GPU_BACKEND=0)
target_compile_definitions(${_cpu_target} PUBLIC
  OPENMX_CPU_SCALAPACK_BLOCK_SIZE=${OPENMX_CPU_SCALAPACK_BLOCK_SIZE})
target_include_directories(${_cpu_target} PUBLIC "${_cpu_backend}/include" "${CMAKE_SOURCE_DIR}/source"
  "${OPENMX_CPU_FFTW_INCLUDE_DIR}" "${OPENMX_CPU_ELPA_INCLUDE_DIR}")
target_compile_options(${_cpu_target} PUBLIC
  "$<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-Wno-unknown-pragmas;-Wno-unused-parameter;-ffp-contract=off>"
  "$<$<COMPILE_LANG_AND_ID:C,IntelLLVM>:-Wno-unknown-pragmas;-Wno-unused-parameter;-fp-model=precise;-ffp-contract=off>"
  "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wno-unused-parameter;-ffp-contract=off>")
# The unit of the host products of the exact exchange asks whether the
# program has the thread functions of OpenBLAS. A build that chose OpenBLAS
# names the library to the unit. Every other build finds the functions through
# weak references, whose tests are right at run time only in
# position-independent code (source/openmx_exact_exchange_host.h).
foreach(_cpu_source IN LISTS _cpu_sources)
  cmake_path(GET _cpu_source FILENAME _cpu_source_name)
  if(_cpu_source_name STREQUAL "Exact_Exchange_Host.c")
    set_property(SOURCE "${_cpu_source}" APPEND PROPERTY COMPILE_OPTIONS ${CMAKE_C_COMPILE_OPTIONS_PIC})
    if(OPENMX_CPU_LINALG_RESOLVED STREQUAL "OPENBLAS")
      set_property(SOURCE "${_cpu_source}" APPEND PROPERTY COMPILE_DEFINITIONS OPENMX_EXX_HOST_BLAS_OPENBLAS)
    endif()
  elseif(_cpu_source_name STREQUAL "openmx_band_kpath_cpu.cpp")
    # The optional two-stage eigensolver and MKL thread control are weak symbols.
    set_property(SOURCE "${_cpu_source}" APPEND PROPERTY COMPILE_OPTIONS ${CMAKE_CXX_COMPILE_OPTIONS_PIC})
  endif()
endforeach()
target_link_libraries(${_cpu_target} PUBLIC OpenMX::core
  "${OPENMX_CPU_ELPA_LIBRARY}" "${OPENMX_CPU_FFTW_LIBRARY}" ${OPENMX_CPU_LINALG_LIBRARIES}
  MPI::MPI_C MPI::MPI_CXX MPI::MPI_Fortran OpenMP::OpenMP_C OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} m)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Include indirect compiler-runtime dependencies and prefer the selected
  # MPI/OpenMP libraries over aliases from another loaded SDK. Keep this
  # after MPI's link options, which may explicitly enable new dtags.
  target_link_libraries(${_cpu_target} PUBLIC "-Wl,--disable-new-dtags")
endif()
if(TARGET openmx_cpu_elpa_build)
  add_dependencies(${_cpu_target} openmx_cpu_elpa_build)
endif()
if(TARGET openmx_cpu_scalapack_build)
  add_dependencies(${_cpu_target} openmx_cpu_scalapack_build)
endif()
# Compiler/MPI environments can advertise non-system library directories as
# implicit link paths. CMake then omits their RPATH, even though a clean login
# shell cannot load the executable. Record the actual linked dependency paths.
# Prefer the C/C++ OpenMP runtime over aliases shipped by another compiler.
set(_cpu_runtime_dirs)
foreach(library IN LISTS OpenMP_C_LIBRARIES OpenMP_CXX_LIBRARIES)
  if(IS_ABSOLUTE "${library}")
    get_filename_component(real_library "${library}" REALPATH)
    get_filename_component(directory "${real_library}" DIRECTORY)
    list(APPEND _cpu_runtime_dirs "${directory}")
  endif()
endforeach()
foreach(library IN LISTS OPENMX_CPU_LINALG_LIBRARIES MPI_C_LIBRARIES MPI_Fortran_LIBRARIES
    OPENMX_CPU_FFTW_LIBRARY OPENMX_CPU_ELPA_LIBRARY)
  if(IS_ABSOLUTE "${library}")
    get_filename_component(directory "${library}" DIRECTORY)
    list(APPEND _cpu_runtime_dirs "${directory}")
  endif()
endforeach()
foreach(library IN LISTS CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES)
  unset(_cpu_fortran_runtime)
  find_library(_cpu_fortran_runtime NAMES "${library}"
    PATHS ${CMAKE_Fortran_IMPLICIT_LINK_DIRECTORIES} NO_DEFAULT_PATH NO_CACHE)
  if(_cpu_fortran_runtime)
    get_filename_component(directory "${_cpu_fortran_runtime}" DIRECTORY)
    list(APPEND _cpu_runtime_dirs "${directory}")
  endif()
endforeach()
list(REMOVE_DUPLICATES _cpu_runtime_dirs)
# System compiler runtimes can live beside an older BLAS with the same
# SONAME. Search selected non-system dependencies before those fallback
# directories, or a custom OpenBLAS build silently runs the system BLAS.
set(_cpu_selected_runtime_dirs)
set(_cpu_system_runtime_dirs)
foreach(directory IN LISTS _cpu_runtime_dirs)
  if(directory IN_LIST CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES OR
     directory MATCHES "^/(usr/)?lib(32|64)?$" OR
     directory STREQUAL "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}" OR
     directory STREQUAL "/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
    list(APPEND _cpu_system_runtime_dirs "${directory}")
  else()
    list(APPEND _cpu_selected_runtime_dirs "${directory}")
  endif()
endforeach()
set(_cpu_runtime_dirs ${_cpu_selected_runtime_dirs} ${_cpu_system_runtime_dirs})
if(APPLE)
  set(_cpu_loader "@loader_path")
else()
  set(_cpu_loader "$ORIGIN")
endif()
set_property(TARGET openmx_cpu_application APPEND PROPERTY BUILD_RPATH
  "${_cpu_loader}/lib" "${_cpu_loader}/../lib" ${_cpu_runtime_dirs})
openmx_compiler_runtime_rpath(openmx_cpu_application CXX)
openmx_compiler_runtime_rpath(openmx_cpu_application Fortran)
if(OPENMX_BUILD_API)
  # mpi_f08.mod must match the compiler that produced it. A working mpif.h
  # interface does not imply binary-compatible module files (HPC-X + GNU).
  include(CheckFortranSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_LIBRARIES MPI::MPI_Fortran)
  check_fortran_source_compiles("program probe
    use mpi_f08
    type(MPI_Comm) :: comm
    comm = MPI_COMM_WORLD
    end program" OPENMX_HAVE_MPI_F08 SRC_EXT F90)
  cmake_pop_check_state()
  set(_api_f08 "${CMAKE_SOURCE_DIR}/source/openmx_api_f08.f90")
  if(OPENMX_HAVE_MPI_F08)
    add_library(openmx_api_f08 STATIC "${_api_f08}")
  else()
    message(STATUS "Compiling the mpi_f08 interface with the MPI installation's ${OPENMX_CPU_RAW_MPI_Fortran}")
    set(_f08_obj "${CMAKE_CURRENT_BINARY_DIR}/openmx_api_f08.o")
    add_custom_command(OUTPUT "${_f08_obj}" "${CMAKE_CURRENT_BINARY_DIR}/openmx_api_f08.mod"
      COMMAND "${OPENMX_CPU_RAW_MPI_Fortran}" -c "${_api_f08}" -o "${_f08_obj}"
      DEPENDS "${_api_f08}" VERBATIM)
    add_library(openmx_api_f08 STATIC "${_f08_obj}")
    set_target_properties(openmx_api_f08 PROPERTIES LINKER_LANGUAGE Fortran)
  endif()
  target_link_libraries(openmx_api_f08 PUBLIC openmx_api MPI::MPI_Fortran)
  target_include_directories(openmx_api_f08 INTERFACE "${CMAKE_BINARY_DIR}")
  if(OPENMX_BUILD_PYTHON_API)
    Python3_add_library(pyopenmx_api MODULE "${CMAKE_SOURCE_DIR}/source/pyopenmx_api.c")
    target_link_libraries(pyopenmx_api PRIVATE openmx_api)
    set_target_properties(pyopenmx_api PROPERTIES LINKER_LANGUAGE CXX BUILD_RPATH "${_cpu_runtime_dirs}")
  endif()
  if(BUILD_TESTING)
    add_executable(openmx_api_smoke "${CMAKE_SOURCE_DIR}/tests/test_external_api.c")
    target_link_libraries(openmx_api_smoke PRIVATE openmx_api)
    set_target_properties(openmx_api_smoke PROPERTIES LINKER_LANGUAGE CXX BUILD_RPATH "${_cpu_runtime_dirs}")
    add_executable(openmx_host_overlap_mpi "${CMAKE_SOURCE_DIR}/tests/host_overlap_mpi.c")
    target_link_libraries(openmx_host_overlap_mpi PRIVATE openmx_api)
    set_target_properties(openmx_host_overlap_mpi PROPERTIES LINKER_LANGUAGE CXX BUILD_RPATH "${_cpu_runtime_dirs}")
    add_executable(openmx_nc_density_mpi "${CMAKE_SOURCE_DIR}/tests/nc_density_mpi.c")
    add_executable(openmx_nc_chain EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/source/openmx.c")
    target_compile_definitions(openmx_nc_chain PRIVATE OPENMX_TEST_NC_CHAIN=1)
    target_link_libraries(openmx_nc_chain PRIVATE openmx_api)
    set_target_properties(openmx_nc_chain PROPERTIES LINKER_LANGUAGE CXX BUILD_RPATH "${_cpu_runtime_dirs}")
    target_link_libraries(openmx_nc_density_mpi PRIVATE openmx_api)
    set_target_properties(openmx_nc_density_mpi PROPERTIES LINKER_LANGUAGE CXX BUILD_RPATH "${_cpu_runtime_dirs}")
    add_test(NAME cpu-nc-density-handoff COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 2
      ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:openmx_nc_density_mpi>" ${MPIEXEC_POSTFLAGS})
    set_tests_properties(cpu-nc-density-handoff PROPERTIES LABELS "integration;cpu;mpi" PROCESSORS 2 TIMEOUT 60
      ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")
    add_test(NAME cpu-api-host-overlap COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 2
      ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:openmx_host_overlap_mpi>" ${MPIEXEC_POSTFLAGS})
    set_tests_properties(cpu-api-host-overlap PROPERTIES LABELS "integration;cpu;mpi" PROCESSORS 2 TIMEOUT 120
      ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")
    add_test(NAME cpu-api-host-lifecycle COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 2
      ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:openmx_api_smoke>" ${MPIEXEC_POSTFLAGS})
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/bad-species.dat" CONTENT "Species.Number -1\n")
    add_test(NAME cpu-api-collective-input COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 2
      ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:openmx_api_smoke>" ${MPIEXEC_POSTFLAGS}
      "${CMAKE_CURRENT_BINARY_DIR}/bad-species.dat" "${CMAKE_SOURCE_DIR}/work/input_example/H2O.dat")
    set_tests_properties(cpu-api-host-lifecycle cpu-api-collective-input PROPERTIES TIMEOUT 60 PROCESSORS 2)
  endif()
endif()
if(BUILD_TESTING)
  # openmx_elpa_cpu.c reads ELPA's kernel override through the environment
  # registry, so the registry module links here as in the application.
  add_executable(openmx_cpu_numerics "${CMAKE_SOURCE_DIR}/tests/cpu_numerics.c"
    "${CMAKE_SOURCE_DIR}/source/openmx_elpa_cpu.c" "${CMAKE_SOURCE_DIR}/source/openmx_env.c"
    "${CMAKE_SOURCE_DIR}/tests/cpu_hermitian.c"
    "${CMAKE_SOURCE_DIR}/tests/band_kpath_cpu.cpp" "${CMAKE_SOURCE_DIR}/source/openmx_band_kpath_cpu.cpp"
    "${CMAKE_SOURCE_DIR}/source/openmx_dense_cpu.c" "${CMAKE_SOURCE_DIR}/source/Exact_Exchange_Host.c"
    "${_cpu_backend}/fortran_runtime.f90")
  target_compile_definitions(openmx_cpu_numerics PRIVATE OPENMX_TEST_CPU_KPATH OPENMX_TEST_CPU_HERMITIAN)
  target_include_directories(openmx_cpu_numerics PRIVATE "${CMAKE_SOURCE_DIR}/source" "${OPENMX_CPU_ELPA_INCLUDE_DIR}")
  set_target_properties(openmx_cpu_numerics PROPERTIES POSITION_INDEPENDENT_CODE ON LINKER_LANGUAGE CXX)
  openmx_compiler_runtime_rpath(openmx_cpu_numerics CXX)
  openmx_compiler_runtime_rpath(openmx_cpu_numerics C)
  openmx_compiler_runtime_rpath(openmx_cpu_numerics Fortran)
  target_link_libraries(openmx_cpu_numerics PRIVATE OpenMX::core MPI::MPI_C MPI::MPI_Fortran
    OpenMP::OpenMP_C OpenMP::OpenMP_CXX
    "${OPENMX_CPU_ELPA_LIBRARY}" ${OPENMX_CPU_LINALG_LIBRARIES} m ${CMAKE_DL_LIBS})
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(openmx_cpu_numerics PRIVATE "-Wl,--disable-new-dtags")
  endif()
  set_property(TARGET openmx_cpu_numerics APPEND PROPERTY BUILD_RPATH ${_cpu_runtime_dirs})
  if(TARGET openmx_cpu_elpa_build)
    add_dependencies(openmx_cpu_numerics openmx_cpu_elpa_build)
  endif()
  if(TARGET openmx_cpu_scalapack_build)
    add_dependencies(openmx_cpu_numerics openmx_cpu_scalapack_build)
  endif()
  add_test(NAME cpu-numerical-toolchain COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 2
    ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:openmx_cpu_numerics>" ${MPIEXEC_POSTFLAGS})
  set_tests_properties(cpu-numerical-toolchain PROPERTIES LABELS "integration;cpu;mpi"
    PROCESSORS 2 TIMEOUT 120 ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")
endif()
message(STATUS "Full CPU application: ${_cpu_source_count} shared source units; no GPU SDK")
