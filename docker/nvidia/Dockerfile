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

# GPU architectures of the fat binary. The tailored Makefile expands this list
# for nvcc (-gencode), nvc (-gpu=cc..), ELPA and MAGMA and leaves GPU_ARCH
# undefined, so GEMMul8 selects its per-arch tuning from the live device. It is
# an ENV so that `make` inside the container keeps the same configuration.
ARG GEMMUL8_GPU_ARCHS="80 86 89 90 100 103 120"
ENV GEMMUL8_GPU_ARCH="${GEMMUL8_GPU_ARCHS}"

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

# Upstream ref (tag or branch) to build, and the commit it must point at. The
# commit is part of the cache key of this step and of everything built from
# the tree, in both stages, so when the tag moves, set OPENMX_COMMIT to its new
# commit and build as usual. Left at the old value, a cached build keeps
# producing the old commit and an uncached one stops here. --no-cache-filter
# build is not a substitute: the runtime stage then reuses its cached layers of
# the old tree. v4.1 is an annotated tag, so this is the commit it refers to
# (git rev-parse 'v4.1^{commit}', or the ^{} line of git ls-remote), not the
# hash of the tag object. The v4.0 recipe is kept in archive/v4.0/.
ARG OPENMX_REF=v4.1
ARG OPENMX_COMMIT=24ff03681c0015a9bd00a3f65b92d01690efb770

WORKDIR /
RUN git clone --depth 1 --branch "${OPENMX_REF}" --recurse-submodules --shallow-submodules \
        https://github.com/dc1394/openmx4.0_gpu.git && \
    head=$(git -C openmx4.0_gpu rev-parse HEAD) && \
    if [ "$head" != "${OPENMX_COMMIT}" ]; then \
        echo "${OPENMX_REF} points at $head, not OPENMX_COMMIT=${OPENMX_COMMIT}" >&2; exit 1; \
    fi

# ELPA's and MAGMA's build scripts assume one GPU architecture and the build
# host's CPU. Unlike a sed, the patch fails loudly if upstream changes them.
WORKDIR /openmx4.0_gpu
COPY third_party-portable.patch /tmp/third_party-portable.patch
RUN patch -p1 --fuzz=0 < /tmp/third_party-portable.patch && \
    rm -f /tmp/third_party-portable.patch

# Apply the NVIDIA image's portable CPU flags and fat-binary settings.
COPY Makefile.patch /tmp/Makefile.patch
RUN patch -p1 --fuzz=0 < /tmp/Makefile.patch && rm /tmp/Makefile.patch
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
# MAGMA's object tree is 3.5 GB of the 7 GPU architectures and nothing links
# against it: make only looks at the installed libmagma.so from here on.
RUN rm -rf build/magma/build

##############
# Stage 2: runtime
##############
FROM toolchain AS runtime

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        vim emacs gnuplot-qt && \
    rm -rf /var/lib/apt/lists/*

ENV OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

# NVIDIA MPS (Multi-Process Service): the entrypoint starts the control daemon
# at container startup whenever a GPU is present (skip with OPENMX_MPS=0), so
# concurrent MPI ranks share each GPU through one context instead of
# time-slicing. The pipe/log directories are pinned here so the daemon and
# every client process (openmx under mpirun, interactive shells) agree on them.
ENV CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps \
    CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log

# Bring over the built OpenMX tree (executables in work/, plus the source tree).
# The executables find libopenmx_core.so and libmagma.so below source/ through
# absolute RPATH entries, so this path must stay the same as in the build stage.
COPY --from=build /openmx4.0_gpu /openmx4.0_gpu

# Python 3 for the scripts in /openmx4.0_gpu/tools, such as compare_gpu_suites.py,
# which README uses to compare every force component with the references. They
# need only the standard library. This is a layer of its own after the tree, so
# changing it neither rebuilds nor re-uploads the tree.
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 && \
    rm -rf /var/lib/apt/lists/*

ENV PATH=/openmx4.0_gpu/work:${PATH}

WORKDIR /work
COPY --chmod=755 entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["/bin/bash"]
