#!/usr/bin/env python3
"""Conditionally register independent timings for the v13 GPU and DNA trials.

This module never launches a computation. The exploratory selection and the
four pilot pairs are decisions about what to measure, not confirmation data.
"""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path

from benchmark_adaptive_scf import digest
from design_scf_v10 import AL, CU, load
from plan_scf_v13 import balanced_seeds, register
from report_scf_v10 import dump, only, paired, timing
from study_scf_v13 import confidence, plan_pairs
from validate_scf_v7 import holm

MIXED = ('MixPilot', 'MixConfirm')
DNA = 'DNAConfirm'


def comparison(root, phase):
    """Yield system, template, arms, number of new pairs and seed."""
    if phase == DNA:
        pilot = load(root/'dna-pilot.json')
        if pilot['hold'] or not pilot['planned']:
            return
        yield 'DNA', 'DNA-1', ('A', 'V7'), pilot['planned'], 1350000
        return
    if phase not in MIXED:
        raise ValueError('unknown phase')
    chosen = load(root/'device-selection.json')['selected']
    if not chosen:
        return
    if chosen not in ('GH', 'GD', 'GHD', 'G64', 'W0', 'W2'):
        raise ValueError('unknown experimental control')
    method, base = ('Grid', 'G0') if chosen.startswith('G') else ('Basis', 'W1')
    if phase == 'MixConfirm':
        sizes = load(root/'device-pilot.json')
        if any(sizes[s]['label'] != chosen for s in (AL, CU)):
            raise ValueError('pilot differs from the selected policy')
        if any(sizes[s]['hold'] or not sizes[s]['planned'] for s in (AL, CU)):
            return
    for i, system in enumerate((AL, CU)):
        pilot = phase == 'MixPilot'
        n = 4 if pilot else sizes[system]['planned']
        yield system, f'{method}-{system}-NS7-1', (base, chosen), n, (1330000 if pilot else 1340000)+i*1000


def tasks(root, phase):
    for system, template, arms, n, seed in comparison(root, phase):
        spec = load(root/'specs'/(template+'.json'))
        if spec['rounds'] != ['warm', 't1'] or spec['system'] != system:
            raise ValueError('wrong pilot template')
        controls = {label:spec['cases'][label] for label in arms}
        for i, trial_seed in enumerate(balanced_seeds(seed,n),1):
            yield f'{phase}-{system}-{i:02}', dict(spec, seed=trial_seed, cases=controls)


def freeze_text(path, data):
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f'changed prospective design in {path.name}')
    else:
        with path.open('x') as out:
            out.write(data)


def record(root, phase):
    new = list(tasks(root,phase))
    if not new:
        print('No eligible comparison for',phase)
        return
    order = root/'launch'/f'confirm-{phase}-order.txt'
    with redirect_stdout(io.StringIO()) as capture:
        register(root,new)
    freeze_text(order,capture.getvalue())
    rules = {'MixPilot':['device-selection.json'],
             'MixConfirm':['device-selection.json','device-pilot.json'],
             DNA:['dna-pilot.json']}
    paths = [order] + [root/p for p in rules[phase]]
    freeze_text(order.with_name(f'confirm-{phase}.sha256'),
                ''.join(f'{digest(f)}  {f.relative_to(root)}\n' for f in paths))
    print(capture.getvalue(),end='')


def assess(pairs, phase, valid):
    if not pairs or len(pairs)%2 or sum(a['index']<b['index'] for a,b in pairs)!=len(pairs)//2:
        raise ValueError('expected balanced independent pairs')
    times = [(a['wall_s'],b['wall_s']) for a,b in pairs]
    if phase == 'MixPilot':
        outcome = plan_pairs('mixed',times)
        if not valid:
            outcome.update(hold=True,planned=None)
    elif phase == 'MixConfirm':
        outcome = timing(pairs)
    elif phase == DNA:
        outcome = confidence([b-1.005*a for a,b in times],.025)
        outcome.update(n=len(times), noninferior=valid and outcome['high_s']<0.)
    else:
        raise ValueError('unknown study phase')
    outcome.update(all_valid=valid)
    return outcome


def summarize(root, rows, meta):
    for phase in (*MIXED, DNA):
        acquired = only(rows, **{'class':phase})
        if not acquired:
            continue
        specs = dict(tasks(root,phase))
        for row in acquired:
            name = row['session']
            if name not in specs or meta[name]['spec']!=specs[name]:
                raise ValueError('unexpected follow-up trial '+name)
        if set(r['session'] for r in acquired)!=set(specs):
            continue
        results = {}
        for system, _, arms, n, _ in comparison(root,phase):
            data = only(acquired, system=system)
            pairs = paired(data,meta,arms)
            if len(pairs)!=n or len(data)!=4*n:
                raise ValueError('wrong number of warm and timed jobs')
            valid = all(r['accepted'] and not r['workspace_warnings'] for r in data)
            results[system] = dict(control=arms[0],label=arms[1],**assess(pairs,phase,valid))
        if phase=='MixConfirm':
            ps = [results[system]['p'] for system in (AL, CU)]
            for system,p in zip((AL,CU),holm([1. if x is None else x for x in ps])):
                r = results[system]
                r.update(holm=p, passed=r['all_valid'] and r['high_s']<0. and p<.05)
            results['supported'] = all(results[s]['passed'] for s in (AL,CU))
        path = {'MixPilot':'device-pilot','MixConfirm':'device-confirmation',
                DNA:'dna-confirmation'}[phase]
        dump(root/(path+'.json'),results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('phase',choices=(*MIXED,DNA))
    args=parser.parse_args()
    record(args.root,args.phase)
