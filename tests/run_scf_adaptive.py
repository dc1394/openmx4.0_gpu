#!/usr/bin/env python3
"""CPU-only integration check of periodic Pulay scheduling and SCF output."""
import argparse
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from benchmark_adaptive_scf import LIMIT, differences, launch


def check_schedule(directory, row, method):
    schedule = re.findall(r'<adaptive_scf> mix=([KVH]) step=(\d+) response_of=(\d+) solve=(\d+)',
                          (directory / 'log').read_text())
    lead = int(method == 'K')
    if (not row['predictions'] or len(schedule) != row['pulay'] or
            any(m != method or int(y) != int(x) + lead - 1 or int(z) != int(x) + lead
                for m, x, y, z in schedule) or
            row['controller_collectives'] != row['pulay'] or
            row['controller_payload_B'] != (364 if method == 'H' else 8) * 8 * row['pulay']):
        raise ValueError(f'{method} incorrect mixing history or MPI payload')


def check_pre_solve(opts, parent, method, case):
    data = 'DATA.PATH ../DFT_DATA19\n' + (ROOT / f'benchmarks/inputs/adaptive/{case}.dat').read_text()
    ref = launch(opts, parent / f'{case}-baseline', 'baseline', data)
    directory = parent / f'{case}-sequential'
    row = launch(opts, directory, 'sequential', data)
    delta = differences(row, ref)
    if (not ref['converged'] or not row['converged'] or row['active'] != 'mixing' or
            not row['changed'] or row['solves'] or
            any(v is not None and v > LIMIT[k] for k, v in delta.items())):
        raise ValueError(f'{case} failed pre-solve mixing check: {delta}')
    if method == 'H' and (not row['site_occupation'] or not row['occupation_eigenvalue']):
        raise ValueError('missing DFT+U occupations')
    check_schedule(directory, row, method)
    print(case, row['steps'], 'SCF iterations, maximum force difference', delta['force'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--ranks', type=int, default=2)
    parser.add_argument('--mpiexec', default='mpiexec --bind-to none')
    opts = parser.parse_args()
    opts.baseline = opts.candidate = opts.binary.resolve(strict=True)
    opts.gpu, opts.cpu, opts.timeout, opts.rank_prefix, opts.threads = None, True, 180, '', 1
    data = 'DATA.PATH ../DFT_DATA19\n' + (ROOT / 'benchmarks/inputs/adaptive/Al4k3.dat').read_text()
    with tempfile.TemporaryDirectory(prefix='adaptive-scf-') as temp:
        parent = Path(temp)
        (parent / 'DFT_DATA19').symlink_to(ROOT / 'DFT_DATA19', target_is_directory=True)
        ref = launch(opts, parent / 'baseline', 'baseline', data)
        if (not ref['converged'] or abs(ref['energy'] + 9.357597269606) > 1e-7 or
                abs(ref['force'][0] + 0.001500394884) > 1e-7 or ref['pulay']):
            raise ValueError('unexpected Al reference state')
        for mode, active in [('diagnostic', 'diagnostic'), ('sequential', 'mixing'), ('oa', 'off')]:
            directory = parent / mode
            row = launch(opts, directory, mode, data)
            delta = differences(row, ref)
            if (not row['converged'] or row['active'] != active or row['solves'] or
                    delta['force'] > 1e-7 or delta['energy_per_atom'] > 1e-8):
                raise ValueError(f'{mode} incorrect CPU fallback or observable: {delta}')
            if active == 'off':
                if row['pulay']:
                    raise ValueError('ineligible OA mode modified history')
                continue
            check_schedule(directory, row, 'K')
            if bool(row['changed']) != (active == 'mixing'):
                raise ValueError(f'{mode} invalid update width')
            print(mode, row['steps'], 'SCF iterations, maximum force difference', delta['force'])
        check_pre_solve(opts, parent, 'V', 'Al4v3slab')
        check_pre_solve(opts, parent, 'H', 'Fe2h5U')


if __name__ == '__main__':
    main()
