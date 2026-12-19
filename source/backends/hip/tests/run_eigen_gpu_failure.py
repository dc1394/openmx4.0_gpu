#!/usr/bin/env python3
"""Exercise the production HIP eigenvalue dispatch with failing device stubs.

Run from the projected native/tests tree. The harness uses the real core,
LAPACK and MPI headers. It requires neither a GPU nor an MPI launcher.
"""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

PRODUCTION = ("Eigen_lapack.c", "EigenBand_lapack.c", "lapack_dstedc1.c",
              "lapack_dstegr1.c", "lapack_dstevx1.c")


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cc", default=os.environ.get("MPICC", "mpicc"))
    parser.add_argument("--mpi-include", type=Path, help="extra MPI include directory")
    parser.add_argument("--rocm", type=Path, default=os.environ.get("ROCM_PATH", "/opt/rocm"))
    parser.add_argument("--libs", default=os.environ.get("LAPACK_LIBS", "-llapack -lblas"))
    parser.add_argument("--core-library", type=Path, default=os.environ.get("OPENMX_CORE_LIBRARY"))
    args = parser.parse_args()
    if not args.core_library or not args.core_library.is_file():
        parser.error("pass --core-library with the built OpenMX core")

    source = root / "source"
    includes = [source, root / "core/include", args.rocm / "include"]
    includes.extend(root / "modules" / name / "include" for name in ("basis", "io", "xc", "exx", "scf"))
    if args.mpi_include:
        includes.append(args.mpi_include)
    with tempfile.TemporaryDirectory(prefix="openmx-eigen-failure-") as tmp:
        binary = Path(tmp) / "eigen_gpu_failure"
        command = [args.cc, "-O2", "-std=gnu11", "-fopenmp", "-D_MPICC_H",
                   "-D__HIP_PLATFORM_AMD__", "-DOPENMX_GPU_BACKEND=OPENMX_BACKEND_HIP",
                   *("-I" + str(p) for p in includes), *(source / name for name in PRODUCTION),
                   root / "tests/eigen_gpu_failure_harness.c", args.core_library,
                   "-Wl,-rpath," + str(args.core_library.resolve().parent),
                   *shlex.split(args.libs), "-lm", "-o", binary]
        subprocess.run(command, check=True)
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
