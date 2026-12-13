#!/bin/sh
set -e
mkdir -p /work

# Bind mounts retain this link between container starts. Leave a correct link
# untouched, including on a read-only mount. Never follow a stale directory
# symlink when replacing it, and keep real files/directories owned by the user.
# The same block as the AMD image's (docker/amd/entrypoint-amd.sh in the
# repository); docker/tests/check_entrypoint.py checks it.
work_link=/work/openmx_work
work_target=/openmx4.0_gpu/work
if [ -L "$work_link" ]; then
    if [ "$(readlink "$work_link")" != "$work_target" ]; then
        ln -sfnT "$work_target" "$work_link"
    fi
elif [ ! -e "$work_link" ]; then
    ln -sT "$work_target" "$work_link"
fi

# `--gpus all` makes the NVIDIA container runtime add host supplementary group
# IDs for device access (e.g. the host's "render" GID that owns /dev/dri) which
# have no entry in this image's /etc/group. The stock /etc/bash.bashrc then runs
# `groups` and warns "cannot find name for group ID <gid>". Give every still
# unnamed supplementary GID a name so the warning disappears. This is GID-value
# agnostic, so it also works on hosts where those GIDs differ.
for gid in $(id -G 2>/dev/null); do
    if ! awk -F: -v g="$gid" '$3==g{f=1} END{exit f?0:1}' /etc/group 2>/dev/null; then
        echo "hostgid_${gid}:x:${gid}:" >>/etc/group 2>/dev/null || true
    fi
done

# Start the NVIDIA MPS control daemon when a GPU is visible. OpenMX runs flat
# MPI (one rank per core), so several ranks land on each GPU; MPS funnels their
# kernels through one shared context instead of time-slicing whole contexts.
# nvidia-cuda-mps-control is injected by the NVIDIA container runtime only when
# the container is started with --gpus, so its absence means "no GPU here" and
# we skip quietly. Start with OPENMX_MPS=0 to opt out.
if [ "${OPENMX_MPS:-1}" != "0" ] && [ -e /dev/nvidiactl ] && \
   command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    mkdir -p "${CUDA_MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps}" \
             "${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-mps-log}" 2>/dev/null || true
    chmod 1777 "${CUDA_MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps}" \
               "${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-mps-log}" 2>/dev/null || true
    if nvidia-cuda-mps-control -d >/dev/null 2>&1; then
        echo "NVIDIA MPS control daemon started (logs: ${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-mps-log})." >&2
    else
        echo "WARNING: could not start NVIDIA MPS control daemon; continuing without MPS." >&2
    fi
fi

# MPI's UCX transport takes about 8 MB per rank from /dev/shm in MPI_Init, and running
# out is a bare SIGSEGV before OpenMX prints anything. Docker's default of 64 MB fails
# at 8 ranks, so name the cause here. The rank count is unknown at this point, hence a
# fixed threshold: 1 GiB serves about 120 ranks. Warn only, since small jobs do run.
shm_kb=$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $2}')
if [ -n "${shm_kb}" ] && [ "${shm_kb}" -lt 1048576 ]; then
    echo "WARNING: /dev/shm is only $((shm_kb / 1024)) MB. MPI uses about 8 MB per rank there and can crash with a segmentation fault if it runs out. Restart the container with --shm-size=4gb." >&2
fi

# NVHPC/OpenACC builds can exceed Docker's default 8 MB stack limit.
ulimit -s unlimited 2>/dev/null || true
exec "$@"
