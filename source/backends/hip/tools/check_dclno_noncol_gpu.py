#!/usr/bin/env python3
"""Check the HIP noncollinear DC-LNO solver against the LAPACK zhegv reference.

Synthetic local problems of three kinds are solved for NUM2 = NUM (SCF 1-2) and NUM2 = 0.6 NUM
(the partial spectrum of SCF >= 3):
  noncollinear    complex spin off-diagonal blocks
  real-blockdiag  real block-diagonal Hamiltonian (collinear spins, no SOC)
  nonmagnetic     equal real spin blocks (exactly degenerate pairs)
with a real overlap, as in DC_NonCol.  The eigenvalues and the projector
sum_k conj(x_k) x_k^T over the returned states are compared with LAPACK zhegv
for conj(H) x = lambda S x, the problem the CPU flow of DC_NonCol solves.
The real overlap and the real Hamiltonians are the inputs for which ROCm
7.2's complex divide and conquer returns NaN vectors without the phase
similarity of openmx_hipsolver_zheevd_gpu, and the nonmagnetic partial case
is where the zheevdx of the former path returned wrong eigenvalues.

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
    parser.add_argument("--run", nargs="*", type=int, metavar="NUMH",
                        help="run after building, for these overlap orders (default 150 250)")
    args = parser.parse_args()
    build = args.cmake_build.resolve()
    target = "check_dclno_noncol_gpu"
    subprocess.run(["cmake", "--build", str(build), "--target", target], check=True)
    binary = build / "diagnostics" / target
    if args.build_dir and args.build_dir.resolve() != binary.parent:
        args.build_dir.mkdir(parents=True, exist_ok=True)
        binary = Path(shutil.copy2(binary, args.build_dir.resolve()))
    print(f"Built {binary}")
    if args.run is not None:
        env = os.environ.copy()
        env.pop("OPENMX_DCLNO_RETRY_TEST", None)
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("BLIS_NUM_THREADS", "4")
        subprocess.run([str(binary), *map(str, args.run)], check=True, env=env)


if __name__ == "__main__":
    main()
