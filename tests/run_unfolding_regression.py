#!/usr/bin/env python3
"""Compare CPU and GPU band unfolding on SiC or spin-polarized bcc Fe.

Run from the repository with an installed GPU binary and the DFT_DATA19
basis files, e.g. python3 tests/run_unfolding_regression.py --output /tmp/sic.
Use --case fe with a fresh output directory for the small-matrix test.
"""
import argparse
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from compare_gpu_suites import read_output
from run_gpu_suites import stop_job
from run_scf_output_regression import input_text


def read_channel(folder, spin, count, columns):
    def table(name, width):
        path = folder / ('result.unfold_' + name + spin)
        rows = [tuple(map(float, line.split())) for line in path.read_text().splitlines()]
        assert len(rows) == count, (path, len(rows))
        assert all(len(r) == width and all(map(math.isfinite, r)) and min(r[2:]) >= 0
                   for r in rows), path
        return rows

    totals, orbitals = table('tot', 3), table('orb', columns)
    assert all(t[:2] == o[:2] for t, o in zip(totals, orbitals))
    return totals, orbitals


def read_weights(folder):
    totals, orbitals = read_channel(folder, 'up', 287, 206)
    # The two members are in different rank files, so they are not adjacent
    # in the merged output. Together they carry unit spectral weight.
    pair = [i for i, (k, e, _) in enumerate(totals)
            if abs(k - 0.180565) < 1e-6 and abs(e + 2.170684) < 1e-4]
    assert len(pair) == 2 and pair[1] > pair[0] + 1, (folder, pair)
    assert all(abs(totals[i][2] - 0.5) <= 1e-7 for i in pair), (folder, pair)
    assert orbitals[pair[0]][2:] == orbitals[pair[1]][2:], folder
    assert max(orbitals[pair[0]][2:]) > 0
    return totals, orbitals


def read_iron_weights(folder):
    # Default k-point count gives both endpoints of all four segments.
    # At P, the 44-dimensional overlap problem used to split the sextets.
    totals, orbitals = [], []
    for spin, count, energy in (('up', 99, -3.195741), ('dn', 93, -1.707140)):
        t, o = read_channel(folder, spin, count, 46)
        sextet = [i for i, (k, e, _) in enumerate(t)
                  if abs(k - 3.800184) < 1e-6 and abs(e - energy) < 1e-4]
        assert len(sextet) == 6, (folder, spin, sextet)
        assert all(o[i][2:] == o[sextet[0]][2:] for i in sextet)
        assert all(abs(t[i][2] - 0.5) <= 1e-7 for i in sextet)
        totals.extend(t)
        orbitals.extend(o)
    return totals, orbitals


def compare(cpu, gpu):
    for label, left, right, limit in zip(('total', 'orbital'), cpu, gpu, (1e-7, 1e-5)):
        assert all(a[0] == b[0] and abs(a[1] - b[1]) <= 1.01e-6 for a, b in zip(left, right))
        delta = max(abs(u - v) for a, b in zip(left, right) for u, v in zip(a[2:], b[2:]))
        print(f'{label} weights, {len(left)} rows, max absolute difference {delta:.3g}')
        assert delta <= limit, (label, delta, limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT / 'work/openmx')
    parser.add_argument('--launcher', default='mpirun --bind-to none')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=('sic', 'fe'), default='sic')
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    iron = args.case == 'fe'
    case = 'BCC_Fe_C_SP_Perfect.dat' if iron else 'SiC_C_NSP_P.dat'
    source = (ROOT / 'work/unfolding_example' / case).read_text()
    threads = '1' if iron else '2'
    command = shlex.split(args.launcher) + ['-np', '2', str(binary), 'input.dat', '-nt', threads]
    results = []
    for gpu in (False, True):
        folder = args.output / ('gpu' if gpu else 'cpu')
        folder.mkdir(parents=True, exist_ok=False)
        settings = {'DATA.PATH': ROOT / 'DFT_DATA19', 'System.Name': 'result', 'level.of.fileout': 1,
                    'scf.eigen.lib': 'gpusolver' if gpu else 'elpa2', 'scf.restart': 'off',
                    'scf.energycutoff': 140, 'scf.maxIter': 100,
                    'scf.Kgrid': '3 3 3' if iron else '3 3 1',
                    'Unfolding.desired_totalnkpt': 0 if iron else 12}
        (folder / 'input.dat').write_text(input_text(source, settings))
        env = dict(os.environ, OPENMX_GPU=str(int(gpu)), OPENMX_GPU_EIGENSOLVER_PROFILE='1',
                   OPENMX_BAND_GPU_SWITCH_NUM='1', OMP_NUM_THREADS=threads, OMP_DYNAMIC='FALSE',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1')
        with (folder / 'run.log').open('w') as log:
            proc = subprocess.Popen(command, cwd=folder, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                if proc.wait(timeout=600):
                    raise RuntimeError(f'OpenMX failed in {folder}')
            except BaseException:
                stop_job(proc)
                raise
        log = (folder / 'run.log').read_text()
        assert 'The calculation was normally finished.' in log, folder
        records = re.findall(r'GPUEIGENPROF [^\n]+info=(\S+)', log)
        assert bool(records) == gpu and all(v == '0' for v in records), folder
        read_output(folder / 'result.out', require_converged=True)
        results.append(read_iron_weights(folder) if iron else read_weights(folder))
    compare(*results)


if __name__ == '__main__':
    main()
