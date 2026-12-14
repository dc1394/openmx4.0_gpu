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

. /openmx-runtime-limits.sh

# Auto-start only when the container exposes a GPU. A caller can opt out
# when sharing a host daemon or running a single process.
case "${OPENMX_MPS:-auto}" in
    0|off|OFF|false|FALSE) exec "$@" ;;
    1|on|ON|true|TRUE|auto) ;;
    *) echo "WARNING: unknown OPENMX_MPS setting. Use auto, 1 or 0. Continuing without MPS." >&2
       exec "$@" ;;
esac
if [ ! -e /dev/nvidiactl ]; then
    if [ "${OPENMX_MPS:-auto}" != auto ]; then
        echo "WARNING: MPS requested but no NVIDIA GPU is visible. Check docker run --gpus all." >&2
    fi
elif ! command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    echo "WARNING: nvidia-cuda-mps-control unavailable. Check NVIDIA container runtime capabilities or set OPENMX_MPS=0." >&2
else
    mkdir -p "${CUDA_MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps}" \
             "${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-mps-log}" 2>/dev/null || true
    chmod 1777 "${CUDA_MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps}" \
               "${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-mps-log}" 2>/dev/null || true
    if nvidia-cuda-mps-control -d >/dev/null 2>&1; then
        echo "NVIDIA MPS control daemon started (logs: ${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-mps-log})." >&2
    else
        echo "WARNING: MPS did not start. Check write access to ${CUDA_MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps} and ${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-mps-log}, or set OPENMX_MPS=0." >&2
    fi
fi

exec "$@"
