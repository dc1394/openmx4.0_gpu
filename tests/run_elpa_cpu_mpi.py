#!/usr/bin/env python3
"""Check the production CPU ELPA adapter against LAPACK with real MPI.

Uses the selected CMake build's compiler and linked ELPA release. No GPU is
used. Run after building OpenMX, for example:
    python3 tests/run_elpa_cpu_mpi.py --build-dir build/cuda
The rectangular process grids, disjoint subcommunicators, partial vectors and
padded, unequal matrix leading dimensions exercise the legacy caller ABI.
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]

DRIVER = (ROOT / "tests/elpa_cpu_mpi.c").read_text()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build/cuda')
    parser.add_argument('--native-source', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--mpiexec', default=os.environ.get('MPIEXEC', 'mpirun'))
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--ranks', type=int, choices=(6, 8), default=6)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--check-elpa-workers', action='store_true',
                        help='Observe ELPA worker IDs through GNU-style linker wrapping (static ELPA with the C omp_get_thread_num ABI)')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    build = args.native_source.resolve().parents[1] if args.native_source else args.build_dir.resolve()
    if not (build / 'CMakeCache.txt').is_file():
        parser.error('Configure a CUDA or HIP build first, or provide --build-dir')
    target = 'openmx_check_elpa_workers' if args.check_elpa_workers else 'openmx_check_elpa'
    subprocess.run(['cmake', '--build', str(build), '--target', target], check=True, timeout=args.timeout)
    binary = build / 'diagnostics' / target
    env = os.environ.copy()
    # Keep BLAS serial here so the worker observation proves ELPA's own
    # OpenMP team, independently of the selected BLAS implementation.
    env.update(OPENMX_GPU='0', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC='FALSE', OMP_MAX_ACTIVE_LEVELS='1', OPENBLAS_NUM_THREADS='1', BLIS_NUM_THREADS='1')
    subprocess.run([*shlex.split(args.mpiexec), '-np', str(args.ranks), '--map-by', f'slot:PE={args.threads}', '--bind-to', 'core', str(binary)],
                   check=True, timeout=args.timeout, env=env)


if __name__ == '__main__':
    main()
