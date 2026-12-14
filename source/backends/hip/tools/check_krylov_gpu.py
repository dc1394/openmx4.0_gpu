#!/usr/bin/env python3
"""Compare the HIP Krylov projected solves with the host BLAS/LAPACK sequence.

For synthetic local problems of Krylov's shapes (n = Msize, m3 = Msize3) every combination of

  OPENMX_KRYLOV_GEMMUL8   gemmul8 (openmx_gemmul8Dgemm) or hipblas (hipblasDgemm)
  OPENMX_KRYLOV_GPU_FUSED fused or per-call
  eigensolver             magma (OPENMX_KRYLOV_GPU_EIGEN_MIN <= m3) or lapack

is run after the preflight of the call (which must admit it) and compared
with the CPU sequence of Krylov_Col (BLAS/LAPACK): the eigenvalues and the
eigenvector rows of C up to their sign.  The best time of --reps solves is
printed with the GEMMul8 workspace of the three products, so the two GEMM
routes and the two eigensolvers can be compared at these sizes.

The configured HIP build supplies the architecture, MPI and math libraries.
Use --cmake-build to select it. Only --run launches the single-rank probe.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    default = root.parent if root.name == "native" else root.parents[2] / "build/hip"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cmake-build", type=Path, default=default)
    parser.add_argument("--build-dir", type=Path, help="optional output directory for a copy of the probe")
    parser.add_argument("--reps", type=int, default=3, help="solves per route; the best time is printed")
    parser.add_argument("--run", nargs="*", metavar="NxM3",
                        help="run after building, for these shapes (default 500x300 700x420 900x540 1100x660)")
    args = parser.parse_args()
    build = args.cmake_build.resolve()
    target = "check_krylov_gpu"
    subprocess.run(["cmake", "--build", str(build), "--target", target], check=True)
    binary = build / "diagnostics" / target
    if args.build_dir and args.build_dir.resolve() != binary.parent:
        args.build_dir.mkdir(parents=True, exist_ok=True)
        binary = Path(shutil.copy2(binary, args.build_dir.resolve()))
    print(f"Built {binary}")
    if args.run is not None:
        env = os.environ.copy()
        for name in ("OPENMX_KRYLOV_GEMMUL8", "OPENMX_KRYLOV_GPU_FUSED", "OPENMX_KRYLOV_GPU_EIGEN_MIN",
                     "OPENMX_KRYLOV_GPU_DGEMM_MIN_FLOPS", "OPENMX_KRYLOV_GPU"):
            env.pop(name, None)
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("BLIS_NUM_THREADS", "1")
        subprocess.run([str(binary), f"--reps={args.reps}", *args.run], check=True, env=env)


if __name__ == "__main__":
    main()
