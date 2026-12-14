# =============================================================================
# OpenMX 4.0 GPU (NVIDIA) image
#   - Compilers / MPI : NVIDIA HPC SDK 26.9 (nvc, nvc++, nvfortran, HPC-X Open MPI)
#   - CUDA            : CUDA Toolkit 13.5 from NVIDIA's apt repository, installed
#                       beside the SDK's bundled 13.3 (no SDK image ships 13.5)
#   - BLAS / LAPACK   : OpenBLAS archives of the SDK, which pick their kernels
#                       from the CPU at run time
#   - ScaLAPACK       : libscalapack_lp64.a from the SDK's HPC-X
#   - FFTW3           : bundled with openmx4.0_gpu, statically linked
#   - ELPA, COSMA,
#     MAGMA, Kokkos   : pinned by openmx4.0_gpu and built below
#
# The image is built without a GPU and runs elsewhere: CPU code targets generic
# x86-64-v3 (AVX2 + FMA) and GPU code is a fat binary (GEMMUL8_GPU_ARCHS).
#
# Published as dc1394/openmx-4.0_gpu-ubuntu24.04:<version>-nvidia, and the same
# image as :latest. The AMD image is built on another machine and shares that
# repository as <version>-amd, so name each tag when pushing, never --all-tags.
# =============================================================================

ARG NVHPC_IMAGE=nvcr.io/nvidia/nvhpc:26.9-devel-cuda13.3-ubuntu24.04

##############
# Stage 0: toolchain, shared by the build and runtime stages
##############
FROM ${NVHPC_IMAGE} AS toolchain

ENV DEBIAN_FRONTEND=noninteractive

# CUDA Toolkit 13.5, which lands in /usr/local/cuda-13.5: compiler, libraries and
# NVML stubs, without the Nsight profilers and GDS tools of cuda-toolkit-13-5.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates wget && \
    wget -qO /tmp/cuda-keyring.deb \
        https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb && \
    echo "d2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba  /tmp/cuda-keyring.deb" | sha256sum -c - && \
    dpkg -i /tmp/cuda-keyring.deb && \
    rm -f /tmp/cuda-keyring.deb && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        cuda-compiler-13-5 cuda-libraries-13-5 cuda-libraries-dev-13-5 cuda-nvml-dev-13-5 && \
    rm -rf /var/lib/apt/lists/*

# The toolkit goes first: the SDK image's PATH and LD_LIBRARY_PATH lead to the
# bundled CUDA 13.3. openmx itself is immune through its DT_RPATH, but the
# post-processing tools carry DT_RUNPATH, which LD_LIBRARY_PATH overrides.
ENV NVHPC_ROOT=/opt/nvidia/hpc_sdk/Linux_x86_64/26.9
ENV PATH=/usr/local/cuda-13.5/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64:${LD_LIBRARY_PATH}

# GPU architectures of the fat binary. The native Makefile expands this list
# for nvcc (-gencode), nvc (-gpu=cc..), ELPA and MAGMA and leaves GPU_ARCH
# undefined, so GEMMul8 selects its per-arch tuning from the live device. It is
# an ENV so that `make` inside the container keeps the same configuration.
ARG GEMMUL8_GPU_ARCHS="80 86 89 90 100 103 120"
ENV GEMMUL8_GPU_ARCH="${GEMMUL8_GPU_ARCHS}" \
    NVHPC_CUDA_VERSION=13.5 \
    OPENMX_CPU_FLAGS="-march=x86-64-v3 -mtune=generic" \
    NVCC_CPU_FLAGS="-Xcompiler -march=x86-64-v3,-mtune=generic" \
    GPUSOLVER2_ELPA_KERNELS=avx2 \
    GPUSOLVER2_ELPA_FCFLAGS="-march=x86-64-v3 -mtune=generic" \
    MAGMA_CPU_FLAGS="-march=x86-64-v3 -mtune=generic" \
    FFTW3_CFLAGS="-O3 -fPIC -march=x86-64-v3 -mtune=generic"

##############
# Stage 1: build
##############
FROM toolchain AS build

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        git build-essential pkg-config ca-certificates wget make \
        autoconf automake libtool m4 patch curl rsync texinfo \
        cmake unzip python3 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /openmx4.0_gpu
COPY . .
WORKDIR /openmx4.0_gpu/source

# One layer per expensive component, so that a failure resumes from the last one.
# FFTW3 comes first because fftw3.h is a generated header: under `make -j` the
# objects that include it could otherwise compile before it is installed.
RUN make -j"$(nproc)" fftw3
# The C++ core (downloads the pinned Kokkos release).
RUN make openmx-core
# ELPA with GPU kernels, COSMA, COSTA and Tiled-MM.
RUN make gpusolver2-stack
# MAGMA, the multi-GPU eigensolver. WITH_MAGMA=auto would skip it because this
# build sees no GPU; once it is installed, the later steps link it automatically.
RUN make MAGMA_JOBS="$(nproc)" magma-stack
RUN make -j"$(nproc)" openmx
# All post-processing tools; `all` also copies every executable to ../work.
RUN make -j"$(nproc)" all
# Retain the work inputs, installed programs, data, notices and shared
# libraries at their link-time paths. Exclude build trees and Git metadata.
WORKDIR /openmx4.0_gpu
RUN sh docker/stage-runtime.sh /runtime/openmx4.0_gpu

FROM toolchain AS runtime
ARG OPENMX_COMMIT=local
LABEL org.opencontainers.image.source=https://github.com/dc1394/openmx4.0_gpu \
      org.opencontainers.image.revision=${OPENMX_COMMIT}

ENV OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

# NVIDIA MPS (Multi-Process Service): the entrypoint starts the control daemon
# at container startup whenever a GPU is present (skip with OPENMX_MPS=0), so
# concurrent MPI ranks share each GPU through one context instead of
# time-slicing. The pipe/log directories are pinned here so the daemon and
# every client process (openmx under mpirun, interactive shells) agree on them.
ENV CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps \
    CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log

# Keep absolute paths to installed shared libraries.
# The executables find libopenmx_core.so and libmagma.so below source/ through
# absolute RPATH entries, so this path must stay the same as in the build stage.
COPY --from=build /runtime/openmx4.0_gpu /openmx4.0_gpu

# Python 3 for the scripts in /openmx4.0_gpu/tools, such as compare_gpu_suites.py,
# which README uses to compare every force component with the references. They
# need only the standard library. This is a layer of its own after the tree, so
# changing it neither rebuilds nor re-uploads the tree.
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 && \
    rm -rf /var/lib/apt/lists/*

ENV PATH=/openmx4.0_gpu/work:${PATH}

WORKDIR /work
COPY --chmod=644 docker/runtime-limits.sh /openmx-runtime-limits.sh
COPY --chmod=755 docker/nvidia/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["/bin/bash"]
