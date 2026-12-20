#!/usr/bin/env python3
"""Exercise real mixed-precision k-dense retry on an eligible GPU with Open MPI."""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from benchmark_adaptive_scf import differences, launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--mpiexec', default='mpirun --bind-to none')
    parser.add_argument('--cuda-include', type=Path,
                        help='instead fail a CUDA workspace allocation before the post-check')
    opts = parser.parse_args()
    opts.baseline = opts.candidate = opts.binary.resolve(strict=True)
    opts.gpu, opts.cpu, opts.timeout, opts.rank_prefix = None, False, 240, ''
    opts.ranks, opts.threads = 4, 2
    os.environ['OPENMX_BAND_GPU_SWITCH_NUM'] = '1'
    data = 'DATA.PATH ../DFT_DATA19\n' + (ROOT / 'benchmarks/inputs/adaptive/Al4k3.dat').read_text()
    with tempfile.TemporaryDirectory(prefix='adaptive-retry-') as temp:
        parent = Path(temp)
        (parent / 'DFT_DATA19').symlink_to(ROOT / 'DFT_DATA19', target_is_directory=True)
        so = parent / 'retry.so'
        compiler = shlex.split(os.getenv('CC', 'cc'))
        if opts.cuda_include:
            compiler.extend(['-DOPENMX_TEST_CUDA_WORKSPACE', '-I', opts.cuda_include])
        subprocess.run(compiler + [
            '-shared', '-fPIC', '-O2', '-I', ROOT / 'modules/scf/include',
            ROOT / 'tests/scf_adaptive_retry.c', '-ldl', '-o', so], check=True)
        ref = launch(opts, parent / 'fp64', 'fp64', data)
        opts.rank_prefix = shlex.join(['env', f'LD_PRELOAD={so}'])
        row = launch(opts, parent / 'retry', 'oa', data)
        log = (parent / 'retry/log').read_text()
        failures = log.count('<retry_test> owner=1 step=7')
        record = re.findall(r'<adaptive_scf> inspect=7 ([^\n]+)', log)
        if (not failures or len(record) != 1 or log.count('<adaptive_scf> mix=K step=7 ') != 1):
            raise ValueError('need a dynamic build with automatic k-dense OA and exactly one history update')
        counters = dict(re.findall(r'(\w+)=(\S+)', record[0]))
        if ((not opts.cuda_include and int(counters['added']) < failures) or
                (opts.cuda_include and 'no room for the' not in log) or
                int(counters['local_fp64']) < failures or
                counters['global_fp64'] != '1'):
            raise ValueError(f'incomplete retry: {record[0]}')
        delta = differences(row, ref)
        if (not row['converged'] or not ref['converged'] or
                delta['force'] > 1e-7 or delta['energy_per_atom'] > 1e-8):
            raise ValueError(f'retry changed the converged state: {delta}')
        print(f'{failures} local failures, collective retry, one history update, '
              f'maximum force difference {delta["force"]:.3e}')


if __name__ == '__main__':
    main()
