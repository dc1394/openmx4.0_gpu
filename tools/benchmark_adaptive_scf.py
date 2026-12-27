#!/usr/bin/env python3
"""Run independent single-point band calculations and compare to native FP64.

Use a fresh directory per job. Keep all failures and all raw results, including
warmups, but only report speed if every measured run passes the physical checks.
See docs/ADAPTIVE_SCF.md for the tested launch settings and tolerance policy.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import time

from compare_gpu_suites import check_convergence, read_output
from run_gpu_suites import group_rss, stop_job

ROOT = Path(__file__).resolve().parents[1]
MODES = ('fp64', 'baseline', 'off', 'diagnostic', 'mixing', 'oa', 'sequential')
# Absolute errors. Printed NC populations have five decimal places. Occupation
# eigenvalues in the collinear LDA+U output have only four decimal places.
LIMIT = dict(energy_per_atom=1e-6, force=1e-5, potential=1e-6, stress=1e-6,
             electrons=1e-5, local_spin=1e-4, total_spin=1e-4,
             site_occupation=1e-4, occupation_eigenvalue=2e-4)


def last(pattern, text):
    records = re.findall(pattern, text, re.M)
    if not records:
        raise ValueError(f'missing record {pattern}')
    return records[-1]


def vector(moment, angles):
    if not angles:
        return [0., 0., moment]
    theta, phi = map(math.radians, angles)
    return [moment * math.sin(theta) * math.cos(phi),
            moment * math.sin(theta) * math.sin(phi), moment * math.cos(theta)]


def populations(text, atoms):
    block = text.rsplit('Total spin moment (muB)', 1)[-1]
    header, table = block.split('\n', 1)
    moment = header.split()
    total = vector(float(moment[0]), list(map(float, moment[-2:])) if 'Angles' in header else [])
    table, _, footer = table.partition('Sum of MulP:')
    spins = []
    for line in table.splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            if (len(fields) not in (6, 8) or int(fields[0]) != len(spins) + 1 or
                    len(spins) >= len(atoms) or fields[1] != atoms[len(spins)][1]):
                raise ValueError('invalid Mulliken table')
            spins.append(vector(float(fields[5]), list(map(float, fields[6:]))))
    if len(spins) != len(atoms):
        raise ValueError('incomplete Mulliken table')
    electrons = float(last(r'^\s*total=\s*(\S+)\s+ideal\(neutral\)', footer))
    sums = re.findall(r'^\s*Sum(?: of occupancy numbers)?\s*=\s*(\S+)', footer, re.M)
    values = re.findall(r'^\s*Individual\s+([^\n]+)', footer, re.M)
    if 'Occupation Number in LDA+U' in footer and len(sums) < len(atoms):
        raise ValueError('incomplete orbital occupations')
    return dict(total_spin=total, spins=spins, electrons=electrons,
                site_occupation=list(map(float, sums)),
                occupation_eigenvalue=[float(x) for row in values for x in row.split()])


def diagnostics(log, steps=None):
    def records(key):
        for line in re.findall(r'<adaptive_scf> (' + key + r'=[^\n]+)', log):
            yield {k: float(v) for k, v in re.findall(r'(\w+)=([^ ]+)', line) if k != 'mix'}
    mixes = list(records('mix'))
    solves = list(records('inspect'))
    ratios = [abs(math.log2(row['r'] / row['prior_q'])) for row in mixes
              if min(row['r'], row['prior_q']) > 1e-24]
    active = re.findall(r'<adaptive_scf> requested=\S+ active=(\S+)', log)
    result = dict(active=active[-1] if active else 'off', pulay=len(mixes),
                  changed=sum(row['alpha0'] != row['alpha'] for row in mixes),
                  guards=sum(row['fallback'] for row in mixes), predictions=len(ratios),
                  median_abs_log2_error=statistics.median(ratios) if ratios else None,
                  max_dN=max((abs(row['dN']) for row in mixes + solves if 'dN' in row), default=None))
    for key in ('solves', 'warm', 'once', 'twice', 'added', 'local_fp64', 'global_fp64', 'check_rank_s'):
        result[key] = sum(row[key] for row in solves)
    result['inspections'] = len(solves)
    if len(set(row['step'] for row in mixes if 'step' in row)) != len(mixes):
        raise ValueError('missing or repeated Pulay update in single-point run')
    if len(set(row['inspect'] for row in solves)) != len(solves):
        raise ValueError('repeated eigensolver check in single-point run')
    if any(row['once'] + row['twice'] + row['local_fp64'] != row['solves'] or
           row['warm'] > row['solves'] for row in solves):
        raise ValueError('inconsistent eigensolver check counters')
    if steps is not None:
        # Logical MPI payload per rank of the adaptive SCF loop only.
        # Excludes initial configuration, the normal solver and its retries.
        # Each mix reports one reduction of 8 doubles (K/V) or 4*91 (H).
        # DFT.c reduces two moment vectors and counters even on FP64 steps.
        # Only an enforcing controller broadcasts a plan and votes on retry.
        eligible = bool(re.search(r'<adaptive_scf> requested=\S+ active=\S+ .*oa_eligible=1\b', log))
        enforcing = eligible and result['active'] in ('sequential', 'oa')
        h = len(re.findall(r'<adaptive_scf> mix=H ', log))
        ndoubles = 8 * (len(mixes) - h) + 364 * h
        ncalls = len(mixes)
        switches = list(records('autopath_updates'))
        if switches:
            if len(switches)!=1:
                raise ValueError('expected a single AutoPath cycle')
            auto = switches[0]
            if auto['autopath_updates'] != len(mixes)+auto['skipped']:
                raise ValueError('missing AutoPath update')
            result.update({k:int(v) for k,v in auto.items()})
            # Old logs voted even after locking the ordinary path.
            votes = result.get('votes', result['autopath_updates'])
            ndoubles += 5*votes + result['grid_minima']
            ncalls += votes + result['grid_minima']
        screening = re.findall(r'<scf_screen> ([^\n]+)', log)
        if screening:
            if len(screening) != 1 or switches or mixes:
                raise ValueError('inconsistent screening-only run')
            screen = dict(re.findall(r'(\w+)=(\S+)', screening[0]))
            ncalls += int(screen['grid_minima']) + int(screen['decided'])
            ndoubles += int(screen['grid_minima'])
            result['screening'] = screen
        if eligible:
            ndoubles += (28 if any('projected' in row for row in solves) else 24) * steps
            ncalls += steps
        if enforcing:
            ndoubles += 5 * steps
            ncalls += steps + len(solves)
        result['controller_collectives'] = ncalls
        result['controller_payload_B'] = (8*ndoubles + (4*len(solves) if enforcing else 0)
                                          + (4*int(screen['decided']) if screening else 0))
    return result


def parse(directory):
    path = directory / 'probe.out'
    log = (directory / 'log').read_text(errors='replace')
    if 'normally finished' not in log:
        raise ValueError('abnormal termination')
    energy, atoms, force, grid = read_output(path)
    props = path.read_text()
    status, steps = last(r'SCF (\w+) after (\d+) steps', log)
    if status not in ('converged', 'unconverged'):
        raise ValueError('invalid SCF status')
    if status == 'converged':
        check_convergence(path, len(atoms), 1)
    stress = re.findall(r'Stress tensor \(Hartree/bohr\^3\)\s*\*+\s*([+\-\d.eE \n]+)', log)
    tensor = list(map(float, stress[-1].split())) if stress else []
    if (tensor or re.search(r'^\s*scf\.stress\.tensor\s+on\b', props, re.I | re.M)) and len(tensor) != 9:
        raise ValueError('incomplete stress tensor')
    mu = float(last(r'Chemical Potential \(Hartree\)\s*=\s*(\S+)', props))
    fastest, slowest = last(r'Total Computational Time\s*=\s*\d+\s+(\S+)\s+\d+\s+(\S+)', log)
    return dict(converged=status == 'converged', steps=int(steps), rank_min_s=float(fastest),
                rank_max_s=float(slowest), energy=energy, atoms=atoms, grid=grid, force=force,
                stress=tensor, potential=mu, **populations(props, atoms), **diagnostics(log, int(steps)))


def differences(row, ref):
    # read_output uses tuples. Archived JSON uses arrays for those same
    # values. Preserve exact coordinate, species and grid comparisons.
    if (tuple(row['grid']) != tuple(ref['grid']) or
            list(map(tuple,row['atoms'])) != list(map(tuple,ref['atoms']))):
        raise ValueError('coordinates, species or grids changed')

    def maximum(key):
        a, b = row[key], ref[key]
        if len(a) != len(b):
            raise ValueError(f'inconsistent {key} counts')
        return max((abs(x - y) for x, y in zip(a, b)), default=None)

    deltas = {key: maximum(key) for key in ('force', 'stress', 'site_occupation', 'occupation_eigenvalue')}
    deltas.update(energy_per_atom=abs(row['energy'] - ref['energy']) / len(ref['atoms']),
                  potential=abs(row['potential'] - ref['potential']),
                  electrons=abs(row['electrons'] - ref['electrons']),
                  total_spin=math.dist(row['total_spin'], ref['total_spin']),
                  local_spin=max(math.dist(a, b) for a, b in zip(row['spins'], ref['spins'])))
    return deltas


def solver_input(mode, data, cpu):
    solver = 'elpa2' if cpu else 'gpusolver'
    data += f'\nscf.eigen.lib {solver}\n'
    if mode not in ('baseline', 'fp64'):
        data += f'scf.Adaptive {mode}\n'
    if mode == 'fp64' or cpu:
        data += 'scf.fp32.enable off\nscf.gemmul8.enable off\n'
    return data


def launch(args, directory, mode, data, setup=None):
    directory.mkdir()
    if setup:
        setup(directory)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    binary = args.baseline if mode in ('baseline', 'fp64') else args.candidate
    if mode == 'fp64' or args.cpu:
        env.update(OPENMX_CUSOLVER_EMULATION='0', OPENMX_EIGEN_REFINE='0')
    (directory / 'input.dat').write_text(solver_input(mode, data, args.cpu))
    cmd = (shlex.split(args.mpiexec) + ['-np', str(args.ranks)] + shlex.split(args.rank_prefix) +
           [str(binary), 'input.dat', '-nt', str(args.threads)])
    peak = 0
    monitor = None
    with (directory / 'gpu').open('w') as gpu, (directory / 'log').open('w') as log:
        if args.gpu is not None:
            monitor = subprocess.Popen(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=memory.used',
                                        '--format=csv,noheader,nounits', '-lms', '250'], stdout=gpu)
        try:
            start = time.monotonic()
            proc = subprocess.Popen(cmd, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                while proc.poll() is None:
                    peak = max(peak, group_rss(proc.pid))
                    if time.monotonic() - start > args.timeout:
                        raise TimeoutError('time limit exceeded')
                    try:
                        proc.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    stop_job(proc)
            wall = time.monotonic() - start
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait()
    if proc.returncode:
        raise ValueError(f'launcher exited {proc.returncode}')
    samples = (directory / 'gpu').read_text().splitlines()
    result = parse(directory)
    result.update(wall_s=wall, peak_group_rss_MiB=peak/2**20,
                  peak_device_MiB=max((int(x) for x in samples if x.isdecimal()), default=None))
    json.dumps(result, allow_nan=False)
    return result


def median_mad(values):
    median = statistics.median(values)
    return [median, statistics.median(abs(x - median) for x in values)]


def summarize(rows, modes, repeats):
    measured = [row for row in rows if row['round'] >= 0]
    ref = next((row for row in measured if row['mode'] == 'fp64' and row.get('converged')), None)
    results = {}
    for mode in modes:
        batch = [row for row in measured if row['mode'] == mode]
        errors = {}
        accepted = []
        for row in batch:
            if not row.get('converged') or not ref:
                continue
            try:
                delta = differences(row, ref)
            except ValueError as exc:
                row['error'] = str(exc)
                continue
            row['delta'] = delta
            for k, value in delta.items():
                if value is not None:
                    errors[k] = max(value, errors.get(k, 0))
            if all(v is None or (math.isfinite(v) and v <= LIMIT[k]) for k, v in delta.items()):
                accepted.append(row)
        summary = dict(expected=repeats, converged=sum(r.get('converged', False) for r in batch),
                       accepted=len(accepted), worst=errors,
                       active=sorted({r['active'] for r in batch if 'active' in r}))
        if len(batch) == repeats == len(accepted):
            for key in ('steps', 'wall_s', 'rank_max_s', 'rank_min_s', 'peak_group_rss_MiB',
                        'peak_device_MiB', 'pulay', 'changed', 'guards', 'predictions', 'inspections',
                        'solves', 'warm', 'once', 'twice', 'added', 'local_fp64', 'global_fp64',
                        'check_rank_s', 'max_dN', 'median_abs_log2_error',
                        'controller_collectives', 'controller_payload_B'):
                samples = [r[key] for r in accepted if r.get(key) is not None]
                if len(samples) == repeats:
                    summary[key] = median_mad(samples)
        results[mode] = summary
    baseline = results['baseline']
    for mode, entry in results.items():
        requested = 'off' if mode in ('fp64', 'baseline') else mode
        active = entry['active'] == [requested]
        if mode in ('mixing', 'sequential'):
            active &= all(row.get('changed', 0) > 0 for row in measured if row['mode'] == mode)
        if mode in ('oa', 'sequential'):
            active &= all(row.get('solves', 0) > 0 for row in measured if row['mode'] == mode)
        if (repeats >= 5 and active and 'wall_s' in entry and 'wall_s' in baseline and
                'wall_s' in results['fp64']):
            entry['speedup'] = baseline['wall_s'][0] / entry['wall_s'][0]
    return results


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def bundled_libraries(executable):
    """A change in the SCF module may only relink libopenmx_core.so."""
    folder = executable.resolve().parent / 'lib'
    return {path.name: digest(path) for path in sorted(folder.glob('libopenmx*.so'))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='single-point probe input from benchmarks/inputs/adaptive')
    parser.add_argument('--baseline', type=Path, required=True, help='unmodified binary for baseline and fp64')
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ranks', type=int, default=4)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--mpiexec', default='mpirun --bind-to none')
    parser.add_argument('--rank-prefix', default='', help='optional wrapper and args before the binary')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--gpu', type=int, help='sample whole-device memory on this NVIDIA GPU')
    parser.add_argument('--modes', nargs='+', choices=MODES[2:], default=MODES[2:])
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--timeout', type=int, default=900)
    args = parser.parse_args()
    if min(args.ranks, args.threads, args.repeats, args.timeout) < 1 or args.warmup < 0:
        parser.error('invalid rank, thread, repeat or timeout setting')
    if args.cpu and args.gpu is not None:
        parser.error('use --gpu only for device runs')
    data = args.input.read_text()
    if (not re.search(r'^\s*System\.Name\s+probe\s*$', data, re.M | re.I) or
            re.search(r'^\s*(DATA\.PATH|scf\.(adaptive|eigen\.lib|fp32\.enable|gemmul8\.enable))\s',
                      data, re.M | re.I)):
        parser.error('use a probe input without path, precision, eigensolver library or adaptive overrides')
    modes = list(dict.fromkeys(['fp64', 'baseline', *args.modes]))
    args.baseline, args.candidate = args.baseline.resolve(), args.candidate.resolve()
    args.output.mkdir(parents=True)
    (args.output / 'DFT_DATA19').symlink_to(ROOT / 'DFT_DATA19', target_is_directory=True)
    data = 'DATA.PATH ../DFT_DATA19\n' + data
    metadata = dict(input=args.input.name, sha256=digest(args.input), baseline=digest(args.baseline),
                    candidate=digest(args.candidate), limits=LIMIT, modes=modes, ranks=args.ranks,
                    threads=args.threads, cpu=args.cpu, warmup=args.warmup, repeats=args.repeats,
                    mpiexec=args.mpiexec, rank_prefix=args.rank_prefix, gpu=args.gpu,
                    environment={k: v for k, v in os.environ.items() if k.startswith('OPENMX_')})
    for name in ('baseline', 'candidate'):
        core = getattr(args, name).parent / 'lib' / 'libopenmx_core.so'
        if core.is_file():
            metadata[name + '_core'] = digest(core)
    (args.output / 'settings.json').write_text(json.dumps(metadata, indent=2) + '\n')
    rows = []
    for i in range(-args.warmup, args.repeats):
        # Rotate order to spread startup and thermal effects across modes.
        at = i % len(modes)
        for mode in modes[at:] + modes[:at]:
            run = args.output / f'{i:03d}-{mode}'
            row = dict(round=i, mode=mode)
            try:
                row.update(launch(args, run, mode, data))
            except (OSError, ValueError, IndexError, KeyError) as exc:
                row['error'] = str(exc)
            rows.append(row)
            print(run.name, row.get('error', ''), row.get('converged'), row.get('steps'),
                  row.get('wall_s'), flush=True)
            (args.output / 'runs.json').write_text(json.dumps(rows, allow_nan=False) + '\n')
    result = summarize(rows, modes, args.repeats)
    (args.output / 'runs.json').write_text(json.dumps(rows, allow_nan=False) + '\n')
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    failed = any(entry['accepted'] != args.repeats for entry in result.values())
    return int(failed or any('error' in row for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
