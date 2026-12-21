#!/usr/bin/env python3
"""Compare a selected OA solve and a forced FP64 retry on the actual FFT grid."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from benchmark_adaptive_scf import LIMIT, differences, launch


def compare_grids(first, second, ranks):
    """Parseval RMS of the change in x and F(x) = x + (stored residual)/w."""
    power = np.zeros(4)
    shells = []
    points = zeros = 0
    exact = True
    grid = None
    for rank in range(ranks):
        a, b = [np.fromfile(folder / f'grid-{rank}.bin', dtype=np.float64)
                for folder in (first, second)]
        if a.size < 4 or a.size != b.size or not np.array_equal(a[:4], b[:4]):
            raise ValueError('inconsistent FFT grid metadata')
        channels, potential, size, volume = a[:4]
        if channels not in (1, 2) or potential not in (0, 1) or min(size, volume) <= 0:
            raise ValueError('expected a collinear K or V grid')
        if grid is not None and not np.array_equal(a[:4], grid):
            raise ValueError('ranks disagree on FFT grid')
        grid = a[:4]
        shape = (2 + 4 * int(channels), -1)
        left, right = a[4:].reshape(shape), b[4:].reshape(shape)
        g2, w = left[:2]
        if not np.array_equal(left[:2], right[:2]) or np.any(w <= 0) or np.any(g2 < 0):
            raise ValueError('unexpected wave numbers or stored weights')
        points += len(g2)
        nonzero = g2 != 0
        zeros += np.count_nonzero(~nonzero)
        inputs = [a[2:].reshape(int(channels), 4, -1)[:, :2].view(np.uint64)
                  for a in (left, right)]
        exact &= np.array_equal(*inputs)
        delta = (left[2:] - right[2:]).reshape(int(channels), 4, -1) / size
        x = delta[:, 0] + 1j * delta[:, 1]
        out = x + (delta[:, 2] + 1j * delta[:, 3]) / w
        # One spin density is half the charge. A scalar potential already
        # contains the whole potential. For two spins use its spin average.
        charge = 1.0 / channels if potential else 2.0 / channels
        factor = 1.0 if potential else 4 * np.pi / g2[nonzero]
        for index, values in enumerate((x, out)):
            scalar = charge * values.sum(axis=0)
            power[index] += np.sum(np.abs(factor * scalar[nonzero])**2)
            if index:
                shells.append((g2[nonzero], np.abs(factor * scalar[nonzero])**2))
                uniform = scalar[~nonzero] * (1 if potential else volume)
                power[2] += np.sum(np.abs(uniform)**2)
                if channels == 2:
                    spin = (values[0] - values[1]) * (0.5 if potential else 1)
                    power[3] += np.sum(np.abs(spin)**2)
    if grid is None or points != grid[2] or zeros != 1 or not np.isfinite(power).all():
        raise ValueError('incomplete or nonfinite grid')
    before, after, uniform, spin = np.sqrt(power).tolist()
    minimum = min(np.min(k, initial=np.inf) for k, _ in shells)
    low = math.sqrt(sum(np.sum(p[k <= 4*minimum]) for k, p in shells))
    return dict(mix='V' if potential else 'K', points=points, exact_input=bool(exact), input_rms=before,
                output_rms=after, low_rms=low, uniform=uniform, spin_rms=spin if channels == 2 else None)


def inspect(folder, step):
    log = (folder / 'log').read_text()
    records = re.findall(rf'<adaptive_scf> inspect={step} ([^\n]+)', log)
    if len(records) != 1:
        raise ValueError(f'expected one OA inspection in step {step}')
    return {k: float(v) for k, v in re.findall(r'(\w+)=(\S+)', records[0])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('input', type=Path)
    parser.add_argument('--solve', type=int, default=8)
    parser.add_argument('--replay-input', action='store_true',
                        help='supply the trial input grid to the reference before solving')
    parser.add_argument('--operator', action='store_true',
                        help='CUDA test build with OPENMX_TEST_SCF_OPERATOR, nonmagnetic one-k/rank DIISK')
    parser.add_argument('--repeat-retry', action='store_true', help='also compare two FP64 retries')
    parser.add_argument('--fp64-pair', action='store_true', help='two FP64 solves at the target step')
    parser.add_argument('--keep', type=Path, help='retain the raw runs in this new directory')
    parser.add_argument('--mode', choices=['oa','sequential'], default='sequential')
    parser.add_argument('--settings', type=Path, help='additional OA controls for both calculations')
    parser.add_argument('--mpiexec', default='mpirun --bind-to none')
    parser.add_argument('--rank-prefix', default='')
    parser.add_argument('--ranks', type=int, default=4)
    parser.add_argument('--threads', type=int, default=2)
    opts = parser.parse_args()
    opts.baseline = opts.candidate = opts.binary.resolve(strict=True)
    opts.gpu, opts.cpu, opts.timeout = None, False, 600
    for key in ('RETRY','REPLAY','OPERATOR','FP64_PAIR'):
        os.environ.pop('SCF_TEST_'+key, None)
    if (opts.operator or opts.repeat_retry or opts.fp64_pair) and not opts.replay_input:
        parser.error('operator and repeated FP64 probes require --replay-input')
    if opts.fp64_pair and opts.repeat_retry:
        parser.error('choose a pair or a repeated retry')
    data = 'DATA.PATH ../DFT_DATA19\n' + opts.input.read_text()
    if opts.settings:
        data += '\n' + opts.settings.read_text()
    with tempfile.TemporaryDirectory(prefix='adaptive-grid-') as temp:
        parent = Path(temp)
        if opts.keep:
            parent=opts.keep.resolve()
            parent.mkdir(parents=True)
        (parent / 'DFT_DATA19').symlink_to(ROOT / 'DFT_DATA19', target_is_directory=True)
        so = parent / 'grid.so'
        compiler = shlex.split(os.getenv('CC', 'cc'))
        subprocess.run(compiler + [
            '-shared', '-fPIC', '-O2', '-I', ROOT / 'modules/scf/include', '-I', ROOT / 'core/include',
            ROOT / 'tests/scf_adaptive_grid.c', '-ldl', '-o', so], check=True)
        trial, retry = parent / 'trial', parent / 'retry'
        opts.rank_prefix = shlex.join(shlex.split(opts.rank_prefix) + [
            'env', f'LD_PRELOAD={so}', f'SCF_TEST_SOLVE={opts.solve}'])
        if opts.operator:
            opts.rank_prefix += ' SCF_TEST_OPERATOR=1'
        if opts.fp64_pair:
            opts.rank_prefix += ' SCF_TEST_FP64_PAIR=1'
        row = launch(opts, trial, opts.mode, data)
        opts.rank_prefix += ' SCF_TEST_RETRY=1'
        if opts.replay_input:
            opts.rank_prefix += ' SCF_TEST_REPLAY=1'
        ref = launch(opts, retry, opts.mode, data)
        if opts.fp64_pair:
            for folder in (trial,retry):
                if f'<adaptive_scf> inspect={opts.solve} ' in (folder/'log').read_text():
                    raise ValueError('unexpected adaptive solve in FP64 control')
        else:
            original, forced = [inspect(folder, opts.solve) for folder in (trial, retry)]
            if (original['global_fp64'] or forced['global_fp64'] != 1 or
                    original['once'] + original['twice'] == 0):
                raise ValueError('expected an accepted OA solve and a single forced retry')
        result = compare_grids(trial, retry, opts.ranks)
        delta = differences(row, ref)
        result.update(case=opts.input.stem, solve=opts.solve, ranks=opts.ranks, replay=opts.replay_input,
                      fp64_pair=opts.fp64_pair, force=delta['force'], energy_per_atom=delta['energy_per_atom'])
        if not opts.fp64_pair:
            result.update(once=int(original['once']), twice=int(original['twice']),
                          local_fp64=int(original['local_fp64']), estimate=original['error'],
                          tolerance=original['tau'])
        if opts.operator:
            from scf_operator import compare_operators
            result['operator'] = compare_operators(trial, retry, opts.ranks)
        if opts.repeat_retry:
            repeat = parent/'repeat'
            other = launch(opts, repeat, opts.mode, data)
            if inspect(repeat,opts.solve)['global_fp64']!=1 or not other['converged']:
                raise ValueError('missing repeated FP64 retry or SCF convergence')
            control = compare_grids(retry, repeat, opts.ranks)
            if not control['exact_input']:
                raise ValueError('FP64 controls have different inputs')
            if opts.operator:
                control['operator'] = compare_operators(retry, repeat, opts.ranks)
            result['repeat'] = control
        print(json.dumps(result, allow_nan=False))
        if opts.replay_input and not result['exact_input']:
            raise ValueError('input replay did not give bitwise equal Fourier components')
        tau = result.get('tolerance', math.inf)
        if (not opts.fp64_pair and not math.isfinite(tau)) or result['input_rms'] > min(1e-10, 0.01 * tau):
            raise ValueError('the two runs had different input grids')
        if 2 * result['output_rms'] > tau:
            raise ValueError('projected RMS exceeds the safety margin')
        if (not row['converged'] or not ref['converged'] or
                any(v is not None and not v <= LIMIT[k] for k, v in delta.items())):
            raise ValueError(f'final observables changed after retry: {delta}')


if __name__ == '__main__':
    main()
