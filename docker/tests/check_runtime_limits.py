#!/usr/bin/env python3
"""Exercise the working-tree startup scripts in a local image, without a GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("amd", "nvidia"))
    parser.add_argument("image")
    args = parser.parse_args()
    docker = Path(__file__).resolve().parents[1]
    script = docker / ("nvidia/entrypoint.sh" if args.backend == "nvidia" else "amd/entrypoint-amd.sh")
    # openmx warns at every start about an OPENMX_* name that it does not know.
    settings = json.loads(subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{json .Config.Env}}", args.image], text=True))
    assert not any(setting.startswith("OPENMX_") for setting in settings), settings
    with tempfile.TemporaryDirectory(prefix="openmx-runtime-") as work:
        def start(shm, stack, mps):
            command = ["docker", "run", "--rm", "--network=none", "--pull=never",
                       "--user", f"{os.getuid()}:{os.getgid()}", "--shm-size", shm,
                       "--ulimit", f"stack={stack}", "-e", "OPENMX_MPS=" + mps,
                       "-e", "NVIDIA_VISIBLE_DEVICES=void", "-v", work + ":/work",
                       "-v", f"{script}:/test-entrypoint.sh:ro",
                       "-v", f"{docker}/runtime-limits.sh:/openmx-runtime-limits.sh:ro",
                       "--entrypoint", "/bin/sh", args.image, "/test-entrypoint.sh",
                       "/bin/sh", "-ec", 'test -L /work/openmx_work && echo reached']
            run = subprocess.run(command, text=True, capture_output=True, timeout=60)
            if run.returncode or run.stdout.strip() != "reached":
                raise RuntimeError(f"{command}: {run.stdout} {run.stderr}")
            return run.stderr

        low = start("64m", "8388608:8388608", "0")
        assert "--shm-size=4gb" in low and "--ulimit stack=-1:-1" in low and "MPS" not in low, low
        normal = start("4g", "8388608:33554432", "auto")
        assert "WARNING:" not in normal, normal
        if args.backend == "nvidia":
            assert "--gpus all" in start("4g", "-1:-1", "1")
            assert "unknown OPENMX_MPS" in start("4g", "-1:-1", "typo")
        print(f"{args.backend} repeated entrypoint, stack, shared memory and MPS policy PASS")


if __name__ == "__main__":
    main()
