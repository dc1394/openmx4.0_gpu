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
    row = launch(opts, directory, 'sequential', data+'\nscf.Adaptive.AutoPath on\nscf.Adaptive.AutoPath.S1 0.1\nscf.Adaptive.AutoPath.S2 0.8\n')
    if 'AutoPath on disabled' not in (directory/'log').read_text():
        raise ValueError(f'{case} did not reject an unsupported automatic width request')
    delta = differences(row, ref)
    if (not ref['converged'] or not row['converged'] or row['active'] != 'mixing' or
            not row['changed'] or row['solves'] or
            any(v is not None and v > LIMIT[k] for k, v in delta.items())):
        raise ValueError(f'{case} failed pre-solve mixing check: {delta}')
    if method == 'H' and (not row['site_occupation'] or not row['occupation_eigenvalue']):
        raise ValueError('missing DFT+U occupations')
    check_schedule(directory, row, method)
    print(case, row['steps'], 'SCF iterations, maximum force difference', delta['force'])


def check_autopath(opts, parent):
    data = 'DATA.PATH ../DFT_DATA19\n' + (ROOT / 'benchmarks/inputs/adaptive/Si8k3.dat').read_text()
    data += '\nscf.Adaptive.VerifyUpdate on\n'
    config='\nscf.Adaptive.AutoPath.S1 0.99\nscf.Adaptive.AutoPath.S2 0.999\n'
    def evaluate(name,mode,text):
        directory=parent/('path-'+name)
        row=launch(opts,directory,mode,text)
        log=(directory/'log').read_text()
        fingerprints=re.findall(r'<scf_verify> step=(\d+) history=(\d+) density=(\w+)',log)
        if not fingerprints or not row['converged']:
            raise ValueError(f'{name}: missing diagnostic or unconverged')
        return row,log,fingerprints

    ref,_,normal=evaluate('A','off',data)
    n0,_,checked=evaluate('N0','mixing',data+'scf.Adaptive.Width none\n')
    if n0['changed'] or not n0['pulay'] or checked!=normal:
        raise ValueError('N0 must estimate but must preserve all nominal updates')
    screen=data+'scf.Adaptive.Width none\nscf.Adaptive.ChargeScreening on\n'
    ns,_,fast=evaluate('NS','mixing',screen)
    _,_,traced=evaluate('NS-trace','mixing',screen+'scf.Adaptive.Trace on\n')
    if fast!=traced or ns['pulay'] or ns['controller_collectives'] or not int(ns['screening']['applied']):
        raise ValueError('screening-only shortcut changed the density or executed the fit')
    rule,_,updates=evaluate('rule','mixing',screen+'scf.Adaptive.Screening.Rule on\n'
                           'scf.Adaptive.Screening.FreeElectron on\n')
    evidence=rule['screening']
    if (updates!=normal or rule['pulay'] or evidence['selected']!='0' or evidence['decided']!='1'
            or evidence['evaluations']!='1' or evidence['votes']!='0' or evidence['applied']!='0'):
        raise ValueError(f'Si8 must take the ordinary path after one observation: {evidence}')
    capped,_,updates=evaluate('scaled','mixing',screen+'scf.Adaptive.Screening.Fixed 0.1\n'
                             'scf.Adaptive.Screening.Scale 2\nscf.Adaptive.Screening.Cap 0.15\n')
    fixed,_,direct=evaluate('fixed','mixing',screen+'scf.Adaptive.Screening.Fixed 0.15\n')
    if (updates!=direct or float(capped['screening']['first_k2'])!=.15 or
            fixed['screening']['last_k2']!=capped['screening']['last_k2']):
        raise ValueError('fixed, scale and cap order')
    for mode in ('off','shadow','on'):
        text=data+config+'scf.Adaptive.Trace on\nscf.Adaptive.ChargeScreening on\n'
        row,log,updates=evaluate(mode,'mixing',text+f'scf.Adaptive.AutoPath {mode}\n')
        events=[dict(re.findall(r'(\w+)=(\S+)',s)) for s in re.findall(r'<scf_trace> (autopath=[^\n]+)',log)]
        if not events or any(int(e['mode'])!=('off','shadow','on').index(mode)
                or e['fit']!=e['response_sums'] or (mode!='on' and e['fit']!='1') for e in events):
            raise ValueError(f'{mode}: inconsistent AutoPath schedule')
        if mode=='off':
            original=updates
        elif mode=='shadow' and updates!=original:
            raise ValueError('shadow changed the trajectory')
        elif mode=='on' and (updates!=normal or any(e['fit']!='0' or float(e['screen2']) for e in events)):
            raise ValueError('locked A must preserve all nominal updates and omit the response')
        if mode=='on' and not (0<row['votes']<=4 and row['votes']<row['autopath_updates']):
            raise ValueError('locked A should not keep voting')
        delta=differences(row,ref)
        if any(v is not None and v>LIMIT[k] for k,v in delta.items()):
            raise ValueError(f'{mode}: physical mismatch {delta}')
        print('Si8', mode, row['steps'], 'SCF iterations, skipped fits', sum(e['fit']=='0' for e in events))

    alt=re.sub(r'(?im)^scf\.Mixing\.EveryPulay\s+1[ \t]*$', 'scf.Mixing.EveryPulay 2',data)
    _,log,_=evaluate('alternate','mixing',alt+config+'scf.Adaptive.AutoPath on\n')
    if 'requires scf.Mixing.EveryPulay 1' not in log or 'path_step=' in log:
        raise ValueError('nonconsecutive Pulay must disable automatic selection')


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
        # Native CPU result from main 4bcc6dbf, with upstream atomic
        # Hartree integration limits. Compare the total energy directly.
        if (not ref['converged'] or abs(ref['energy'] + 9.357598726660) > 1e-7 or
                abs(ref['force'][0] + 0.001500393852) > 1e-7 or ref['pulay']):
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
        check_autopath(opts, parent)


if __name__ == '__main__':
    main()
