# Sourced by the CUDA tests and measurement scripts from tests/ or tools/.
# Use the native build's defaults, retaining the probes' public overrides.
. "$test_root/source/openmx_cuda_defaults.mk"
sdk_root=${NVHPC_ROOT:-$OPENMX_DEFAULT_NVHPC_ROOT}
cuda_version=${NVHPC_CUDA_VERSION:-$OPENMX_DEFAULT_CUDA_VERSION}
cuda_root=${CUDA_HOME:-${NVHPC_CUDA_HOME:-/usr/local/cuda-$cuda_version}}
if [ -z "${CUDA_HOME:-}${NVHPC_CUDA_HOME:-}" ] && [ ! -f "$cuda_root/include/cuda.h" ]; then
    cuda_root=$sdk_root/cuda/$cuda_version
fi
math_root=${CUDA_MATH_ROOT:-$cuda_root}
nvcc=${NVCC:-$cuda_root/bin/nvcc}
host_cxx=${NVCC_HOST:-$sdk_root/compilers/bin/nvc++}

# The SDK's MPI selector needs its own comm_libs tree with an external CUDA.
if [ -z "${NVCOMPILER_COMM_LIBS_HOME:-}" ]; then
    for comm in "$sdk_root"/comm_libs/*/hpcx; do
        [ -d "$comm" ] || continue
        export NVCOMPILER_COMM_LIBS_HOME=${comm%/hpcx}
        [ "$NVCOMPILER_COMM_LIBS_HOME" != "$sdk_root/comm_libs/$cuda_version" ] || break
    done
fi
