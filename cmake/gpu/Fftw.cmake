# The release includes the generated codelets absent from the Git checkout.
# Configure upstream's own CMake project separately with the selected C compiler.
include(ExternalProject)
openmx_gpu_setting(FFTW3_PREFIX "${_private}/fftw3-install")
openmx_gpu_setting(FFTW3_RELEASE_TARBALL "${_third}/fftw-3.3.11.tar.gz")
openmx_gpu_setting(FFTW3_CC "${NVHPC_COMPILER_BIN}/nvc")
openmx_gpu_setting(FFTW3_CFLAGS "")
option(OPENMX_FFTW_X86_SIMD "Build the x86 SSE2, AVX and AVX2 FFTW codelets" OFF)
set(_fftw_url "${FFTW3_RELEASE_TARBALL}")
if(NOT EXISTS "${_fftw_url}")
  set(_fftw_url https://fftw.org/fftw-3.3.11.tar.gz)
endif()
set(_fftw_lib "${FFTW3_PREFIX}/lib/libfftw3.a")
set(_fftw_include "${FFTW3_PREFIX}/include")
# Changing compiler requires a fresh CMake compiler probe.
string(SHA256 _fftw_key "${FFTW3_CC}|${FFTW3_CFLAGS}|${OPENMX_FFTW_X86_SIMD}")
string(SUBSTRING "${_fftw_key}" 0 12 _fftw_key)
ExternalProject_Add(fftw3
  PREFIX "${_gpu_build}/fftw-${_fftw_key}"
  URL "${_fftw_url}" URL_HASH SHA256=5630c24cdeb33b131612f7eb4b1a9934234754f9f388ff8617458d0be6f239a1
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE UPDATE_COMMAND "" PATCH_COMMAND ""
  CONFIGURE_COMMAND ${_cuda_env} "${CMAKE_COMMAND}" -S <SOURCE_DIR> -B <BINARY_DIR>
    -G "${CMAKE_GENERATOR}" "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 "-DCMAKE_C_COMPILER=${FFTW3_CC}"
    "-DCMAKE_C_FLAGS=${FFTW3_CFLAGS}" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS_RELEASE=-DNDEBUG
    -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTS=OFF -DCMAKE_INSTALL_LIBDIR=lib
    "-DCMAKE_INSTALL_PREFIX=${FFTW3_PREFIX}" -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    "-DENABLE_SSE2=${OPENMX_FFTW_X86_SIMD}" "-DENABLE_AVX=${OPENMX_FFTW_X86_SIMD}"
    "-DENABLE_AVX2=${OPENMX_FFTW_X86_SIMD}"
  BUILD_COMMAND ${_cuda_env} "${CMAKE_COMMAND}" --build <BINARY_DIR> --parallel "${OPENMX_BUILD_JOBS}"
  INSTALL_COMMAND "${CMAKE_COMMAND}" --install <BINARY_DIR>
  BUILD_BYPRODUCTS "${_fftw_lib}" "${_fftw_include}/fftw3.h")
