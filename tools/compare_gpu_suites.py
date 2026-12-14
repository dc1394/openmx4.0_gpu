#!/usr/bin/env python3
"""Compare two .out files or suite runs, including every force component.

Either layout can be compared with the other or with its bundled references.
Timings use each case's native elapsed time, even when cases share one MPI job.
Planned cases from command.json are also checked: an unfinished or interrupted
run cannot pass by reporting only its completed prefix.
"""
import argparse
import json
import math
from pathlib import Path
import re


def check_convergence(path, count, steps):
    trajectory = path.with_suffix('.md')
    with trajectory.open() as stream:
        frames = 0
        for line in stream:
            if not line.strip():
                continue
            frames += 1
            if int(line) != count:
                raise ValueError(f'{trajectory}: atom count changed at frame {frames}')
            header = next(stream, '')
            if not re.search(r'\bscf_conv=\s*1\s*$', header):
                raise ValueError(f'{trajectory}: missing or unconverged SCF at frame {frames}')
            for _ in range(count):
                if not next(stream, '').strip():
                    raise ValueError(f'{trajectory}: incomplete frame {frames}')
        if not frames or (steps and steps != frames):
            raise ValueError(f'{trajectory}: {frames} frames for {steps} total energies')


def read_output(path, require_converged=False):
    text = path.read_text()
    summaries = re.findall(r'^\s*Utot\.\s+(\S+)', text, re.M)
    # Cluster-LNO can omit the Utot. summary. In both formats use the last
    # energy with the final force block, including in multi-step outputs.
    energies = summaries or re.findall(r'^\s*Utot\s*=\s*(\S+)', text, re.M)
    if not energies:
        raise ValueError(f'Missing total energy: {path}')
    energy = float(energies[-1])
    _, marker, block = text.rpartition('<coordinates.forces')
    lines = block.strip().splitlines()
    if not marker or not lines:
        raise ValueError(f'Missing forces: {path}')
    count = int(lines[0])
    if count < 1 or len(lines) < count + 2 or lines[count+1].strip() != 'coordinates.forces>':
        raise ValueError(f'Incomplete force block: {path}')
    atoms, forces = [], []
    for line in lines[1:count+1]:
        fields = line.split()
        if len(fields) < 8:
            raise ValueError(f'Incomplete force record: {path}')
        atoms.append((int(fields[0]), fields[1], *map(float, fields[2:5])))
        forces.extend(map(float, fields[5:8]))
    if (not all(map(math.isfinite, [energy, *forces])) or
            any(not all(map(math.isfinite, atom[2:])) for atom in atoms)):
        raise ValueError(f'Incomplete or nonfinite output: {path}')
    grids = []
    for i in (1, 2, 3):
        values = re.findall(rf'^\s*Num.Grid{i}\.\s+(\d+)', text, re.M)
        if not values:
            raise ValueError(f'Missing grid dimension {i}: {path}')
        grids.append(int(values[-1]))
    if require_converged:
        check_convergence(path, count, len(summaries))
    return energy, atoms, forces, tuple(grids)


def differences(before, after, args):
    be, ba, bf, bg = read_output(before, args.require_converged and not args.reference)
    ce, ca, cf, cg = read_output(after, args.require_converged)
    # Bundled coordinates can differ in the last printed decimal place.
    tolerance = 1.000001e-5 if args.reference else 0.0
    same_atoms = len(ba) == len(ca) and all(
        x[:2] == y[:2] and all(abs(u-v) <= tolerance for u, v in zip(x[2:], y[2:]))
        for x, y in zip(ba, ca))
    if not same_atoms or bg != cg:
        raise ValueError(f'{after}: atom positions or integration grids differ')
    de = abs(be - ce)
    df = max(abs(x-y) for x, y in zip(bf, cf))
    return de, df, de <= args.energy_tolerance and df <= args.force_tolerance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path, nargs='?')
    parser.add_argument('--reference', action='store_true',
                        help='check one run directory against the bundled references')
    parser.add_argument('--energy-tolerance', type=float, default=1e-7)
    parser.add_argument('--force-tolerance', type=float, default=1e-7)
    parser.add_argument('--require-converged', action='store_true',
                        help='require scf_conv=1 for every frame in each run’s .md file')
    args = parser.parse_args()
    if not all(math.isfinite(x) and x >= 0 for x in (args.energy_tolerance, args.force_tolerance)):
        parser.error('tolerances must be finite and nonnegative')
    if args.reference == (args.candidate is not None):
        parser.error('provide two run directories, or --reference and one run directory')
    if args.baseline.is_file() or (args.candidate and args.candidate.is_file()):
        if args.reference or not args.baseline.is_file() or not args.candidate.is_file():
            parser.error('provide two .out files or two suite directories')
        try:
            de, df, ok = differences(args.baseline, args.candidate, args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"abs ΔE {de:.6g} Ha, max abs ΔF {df:.6g} Ha/bohr, {'OK' if ok else 'FAIL'}")
        return int(not ok)
    if args.reference:
        args.candidate = args.baseline
    def results(folder):
        path = folder / 'results.json'
        return {r['case']: r for r in json.loads(path.read_text())} if path.exists() else {}

    baseline = {} if args.reference else results(args.baseline)
    candidate = results(args.candidate)
    input_directories = {}
    together = {}
    expected_cases = set()
    for folder in (args.baseline, args.candidate):
        metadata = folder / 'command.json'
        info = json.loads(metadata.read_text()) if metadata.exists() else {}
        input_directories[folder] = info.get('input_directory', 'large3_example')
        together[folder] = info.get('together', False)
        expected_cases.update(info.get('cases') or [])
    if input_directories[args.baseline] != input_directories[args.candidate]:
        parser.error('Cannot compare different test suites')
    failed = False
    cases = baseline.keys() | candidate.keys() | expected_cases
    if not cases:
        parser.error('No test cases found in results.json or command.json')
    print('| Case | Before (s) | After (s) | Speedup | abs ΔE (Ha) | Max abs ΔF (Ha/bohr) | Status |')
    print('|---|---:|---:|---:|---:|---:|---|')
    for name in sorted(cases):
        b = {'status': 'completed'} if args.reference else baseline.get(name, {})
        c = candidate.get(name, {})
        if b.get('status') != 'completed' or c.get('status') != 'completed':
            print(f"| {name} | — | — | — | — | — | {b.get('status', 'missing')} / {c.get('status', 'missing')} |")
            failed = True
            continue
        def output(folder, reference=False):
            input_directory = input_directories[folder]
            parent = folder / ('together' if together[folder] else name)
            inp = parent / input_directory / (name + '.dat')
            system = re.search(r'^System.Name\s+(\S+)', inp.read_text(), re.M | re.I)[1]
            if reference:
                parent /= input_directory
            return parent / (system + '.out')
        de, df, ok = differences(output(args.baseline, args.reference), output(args.candidate), args)
        failed |= not ok
        ct = c['elapsed_seconds']
        bt = 'reference' if args.reference else f"{b['elapsed_seconds']:.2f}"
        speedup = '—' if args.reference else f"{b['elapsed_seconds']/ct:.2f}×"
        print(f"| {name} | {bt} | {ct:.2f} | {speedup} | {de:.3g} | {df:.3g} | {'OK' if ok else 'FAIL'} |")
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
