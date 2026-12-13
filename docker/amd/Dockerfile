# =============================================================================
# OpenMX 4.0 GPU (AMD) image: ROCm, OpenMPI, OpenBLAS, ScaLAPACK and FFTW3.
# CPU code targets generic x86-64-v3 (AVX2 + FMA). GPU code targets OPENMX_GPU_ARCH.
# =============================================================================
ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:10.1.0-full@sha256:5ed1362ea542a928651e4c710b44024ebe98870f74159cb70f0265aec8ef0abe

FROM ${ROCM_IMAGE} AS toolchain
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates python3 make openmpi-bin libopenmpi-dev \
        libopenblas-dev libscalapack-openmpi-dev libfftw3-dev && \
    rm -rf /var/lib/apt/lists/*

FROM toolchain AS build
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        git build-essential pkg-config cmake autoconf automake libtool libtool-bin \
        m4 patch unzip rsync wget curl && \
    rm -rf /var/lib/apt/lists/*

ARG OPENMX_REF=v4.1
# The commit OPENMX_REF must point at. It is part of the cache key of everything
# built from the tree, in both stages, so update it whenever the tag moves.
ARG OPENMX_COMMIT=24ff03681c0015a9bd00a3f65b92d01690efb770
ARG OPENMX_GPU_ARCH=gfx1200
WORKDIR /
RUN git clone --depth 1 --branch "${OPENMX_REF}" --recurse-submodules --shallow-submodules \
        https://github.com/dc1394/openmx4.0_gpu.git && \
    head=$(git -C openmx4.0_gpu rev-parse HEAD) && \
    if [ "$head" != "${OPENMX_COMMIT}" ]; then \
        echo "${OPENMX_REF} points at $head, not OPENMX_COMMIT=${OPENMX_COMMIT}" >&2; exit 1; \
    fi
WORKDIR /openmx4.0_gpu

# The HIP makefile targets the build host. grep stops the build if a flag was missed.
RUN sed -i -E \
        -e '/^[[:space:]]*#/! s/-mtune=native -march=native/-march=x86-64-v3 -mtune=generic/g' \
        -e 's/^(SDG_CPU_BASELINE_FLAGS \?= -march=x86-64-v2) -mtune=native/\1 -mtune=generic/' \
        source/backends/hip/Makefile && \
    ! grep -nE '^[^#]*-m(arch|tune)=native' source/backends/hip/Makefile

RUN cmake -S . -B build/hip \
        -DOPENMX_GPU_BACKEND=HIP -DOPENMX_GPU_ARCH="${OPENMX_GPU_ARCH}" \
        -DOPENMX_HIP_ROCM_ROOT=/opt/rocm \
        -DOPENMX_HIP_MPI=OPENMPI -DOPENMX_HIP_MPI_ROOT=/usr \
        -DOPENMX_HIP_LINALG=OPENBLAS \
        -DOPENMX_BUILD_JOBS="$(nproc)"

# One layer per expensive component, so that a failure resumes from the last one.
RUN cmake --build build/hip --target openmx_core
ENV NATIVE_OPTS="OPENMX_HOST_CONFIG=/openmx4.0_gpu/build/hip/hip-host-toolchain.mk OPENMX_SOURCE_ROOT=/openmx4.0_gpu/source OPENMX_CORE_LIBRARY=/openmx4.0_gpu/build/hip/core/libopenmx_core.so"
RUN make -C build/hip/native/source ${NATIVE_OPTS} ARCH="${OPENMX_GPU_ARCH}" GPUSOLVER2_JOBS="$(nproc)" gpusolver2-stack
RUN make -C build/hip/native/source -j"$(nproc)" ${NATIVE_OPTS} ARCH="${OPENMX_GPU_ARCH}" GPUSOLVER2_JOBS="$(nproc)" \
        /openmx4.0_gpu/build/hip/native/source/third_party/magma/lib/libmagma.a
RUN cmake --build build/hip
RUN cmake --install build/hip
# The post-processing tools; CMake builds only openmx.
RUN make -C build/hip/native/source -j"$(nproc)" ${NATIVE_OPTS} ARCH="${OPENMX_GPU_ARCH}" GPUSOLVER2_JOBS="$(nproc)" DESTDIR=/openmx4.0_gpu/work all

FROM toolchain AS runtime
ARG OPENMX_COMMIT=24ff03681c0015a9bd00a3f65b92d01690efb770
LABEL org.opencontainers.image.source=https://github.com/dc1394/openmx4.0_gpu \
      org.opencontainers.image.revision=${OPENMX_COMMIT} \
      org.opencontainers.image.version=4.1-amd
RUN apt-get update && \
    apt-get install -y --no-install-recommends vim emacs gnuplot-qt && \
    rm -rf /var/lib/apt/lists/*
ENV OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
# The settings of the Radeon validation recorded in the README.
ENV HSA_ENABLE_SDMA=0 HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
# Ubuntu's OpenBLAS keeps its own thread pool, sized to all CPUs in every rank
# unless told otherwise. Raise this together with -nt.
ENV OPENBLAS_NUM_THREADS=1
COPY --from=build /openmx4.0_gpu /openmx4.0_gpu
ENV PATH=/openmx4.0_gpu/work:${PATH}
WORKDIR /work
COPY --chmod=755 entrypoint-amd.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["/bin/bash"]
