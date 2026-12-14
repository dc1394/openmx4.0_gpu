#!/usr/bin/env python3
"""Prepare or build the synthetic DC-LNO benchmark from a configured GPU tree.

The CMake target uses the application's solver, toolchain, libraries and GPU
architecture. The benchmark must be run separately with the desired MPI ranks,
CPU binding and device visibility. It does not change any OpenMX thresholds.
"""
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess


def main():
    here = Path(__file__).absolute()
    root = here.parents[1]
    if root.name == "native":
        default = root.parent
        root = (root / "cmake").resolve().parent
    elif root.name == "hip":
        root = root.parents[2]
        default = root / "build/hip"
    else:
        default = root / "build/cuda"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmake-build", type=Path, default=default, help="configured CUDA or HIP build tree")
    parser.add_argument("--build-dir", type=Path, help="optional directory for a copy of the source and program")
    parser.add_argument("--build", action="store_true", help="compile without launching MPI")
    args = parser.parse_args()
    build = args.cmake_build.resolve()
    command = ["cmake", "--build", str(build), "--target", "bench_dclno_solver"]
    binary = build / "diagnostics/bench_dclno_solver"
    if args.build_dir:
        args.build_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "tools/bench_dclno_solver.c", args.build_dir)
    if args.build:
        subprocess.run(command, check=True)
        if args.build_dir and args.build_dir.resolve() != binary.parent:
            binary = Path(shutil.copy2(binary, args.build_dir))
    else:
        print(shlex.join(command))
    print("OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 timeout 20m mpirun -np 8 "
          + shlex.quote(str(binary)))


if __name__ == "__main__":
    main()
