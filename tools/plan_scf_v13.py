#!/usr/bin/env python3
"""Prospective confirmation sets. Keep the v10 baseline inputs and runner intact."""
import argparse
import json
from pathlib import Path
import random

from benchmark_adaptive_scf import digest
from benchmark_scf_v10 import schedule
from design_scf_v10 import FE
from plan_scf_v10 import AL, CU, SMALL, HISTORY, PAIR, SCREEN, case, freeze, spec


def balanced_seeds(seed, count):
    """Choose the order before sampling. Warm and timed orders are shuffled separately."""
    if count <= 0 or count % 2:
        raise ValueError('a positive even number of paired startups is required')
    orders = [0, 1] * (count // 2)
    random.Random(seed).shuffle(orders)
    probe = dict(cases={'A': {}, 'B': {}}, rounds=PAIR)
    for order in orders:
        while True:
            seed += 1
            first = list(schedule(dict(probe, seed=seed)))[2][2]
            if first == 'AB'[order]:
                yield seed
                break


def arm(base, history, cpu=False, **opts):
    return case(base, {HISTORY: history, **opts}, native=not cpu)


def basic(inputs):
    """Tables on pages 12 and 13. Old timings never enter the new samples."""
    cpu = {'A': arm('A5', 15, True), 'NS': arm('NS', 7, True)}
    for i, seed in enumerate(balanced_seeds(1301000, 12), 1):
        yield f'Cpu-{i:02d}', spec(inputs, AL, seed, cpu, PAIR, cpu=True)
    yield 'Cpu-D', spec(inputs, AL, 1301090, cpu, ['diag'], cpu=True)
    small = {'A': cpu['A'], 'NS': arm('NS', 15, True),
             'FE': arm('NS', 15, True, **{SCREEN+'FreeElectron': 'on'})}
    yield 'Small-D', spec(inputs, SMALL, 1301100, small, ['diag'], cpu=True)
    yield 'Small-1', spec(inputs, SMALL, 1301101, small, ['t1'], cpu=True)

    for j, (system, histories) in enumerate([(AL, [15]), (CU, [12, 30])]):
        cases = {}
        for h in histories:
            cases['A'+str(h)] = arm('A5', h)
            cases['NS'+str(h)] = arm('NS', h)
        cases['NS7'] = arm('NS', 7)
        seed = 1302000+100*j
        yield f'Native-{system}-D', spec(inputs, system, seed, cases, ['diag'])
        for i in range(1, 5):
            yield f'Native-{system}-{i}', spec(inputs, system, seed+i, cases, PAIR)

    iron = {label: arm(key, 12, **{'scf.Mixing.EveryPulay': 1})
            for label, key in [('A1', 'A5'), ('NS', 'NS'), ('K2S', 'K2S')]}
    for i in range(1, 17):
        yield f'Iron-{i:02d}', spec(inputs, FE, 1302200+i, iron, PAIR)


def spin_controls(inputs):
    """Exploratory diagnostics keep trace reductions out of timed jobs."""
    for diag in (True, False):
        conditions = {}
        for label in ['NS', 'K0S', 'K1S', 'K2RS', 'K2S', 'Fixed20', 'Fixed40', 'Fixed80',
                      'A2']+(['A1'] if diag else []):
            opts = {'scf.Mixing.EveryPulay': 2 if label=='A2' else 1}
            key = label if not label.startswith('A') else 'A5'
            if label.startswith('Fixed'):
                key = 'K1S'
                opts['scf.Adaptive.FixedWidths'] = '0.20 0.'+label[5:]
            if diag:
                opts['scf.Adaptive.Trace'] = 'on'
            conditions[label] = arm(key, 12, **opts)
        yield 'Widths-'+('D' if diag else '1'), spec(inputs, FE, 1302300+int(diag),
                                                    conditions, ['diag'] if diag else PAIR)


def supplemental(root, level=1):
    inputs = root/'inputs'
    if level==1:
        yield from spin_controls(inputs)
    for i,row in enumerate(json.loads((root/'launch/holdout.json').read_text())):
        system = row['system']
        opts = {HISTORY:15}
        fe = {**opts, SCREEN+'FreeElectron':'on', SCREEN+'Electrons':row['model_electrons']}
        if level==1:
            if row['group']=='floor':
                cases = {'A':case('A5', opts)}
                for label,f in [('FE',0),('L05',.05),('L15',.15)]:
                    cases[label]=case('NS',{**fe,SCREEN+'Floor':f})
                yield 'Floor-'+system, spec(inputs, system, 1302400+i, cases, ['warm','t1','diag'])
            else:
                gate = {**fe, SCREEN+'Rule':'on'}
                cases = {'A':case('A5', opts), 'FE':case('NS', fe), 'Rule':case('NS', gate),
                         'Scoped':case('NS', {**gate, SCREEN+'Scope':row['scope']})}
                yield 'Hold-'+system, spec(inputs, system, 1302500+i, cases)
        if system in ('Al24slabV15','Al64k2T600'):
            continue  # matching strict reference retained from v10
        controls = {**opts, 'scf.maxIter':180, 'scf.criterion':'1e-'+str(10+level)}
        strict = 'NS' if row['scope'] in ('bulk-metal','vacuum') else 'A5'
        if level==3:
            strict = 'NS'
            controls.update(fe)
        ref = {'Strict':case(strict, controls, True)}
        if level==1:
            ref['Ordinary']=case('A5' if strict=='NS' else 'NS', controls, True)
        yield f'Ref{level}-'+system, spec(inputs, system, 1302600+100*level+i, ref, ['ref'])


def mixed_trials(root):
    """Keep the two control measurements separate: 4 pairs x (5+3) x 3 jobs."""
    inputs = root/'inputs'
    for j,system in enumerate((AL,CU)):
        seed=1303000+100*j
        replay = {'H_and_D':case('NS',{HISTORY:7,'scf.Adaptive.GridReplay':'on',
                                      'scf.Adaptive.Trace':'on'})}
        yield 'ReplayGrid-'+system,spec(inputs,system,seed,replay,['probe'])
        for group in ('A','NS'):
            history = 7 if group=='NS' else 15 if system==AL else 12
            base = 'NS' if group=='NS' else 'A5'
            name = '-'+system+'-'+group+str(history)
            start = seed+(10 if group=='A' else 20)
            replay = {'W2':case(base,{HISTORY:history,'scf.Adaptive.BasisReuse':'W2',
                                     'scf.Adaptive.BasisReplay':'on','scf.Adaptive.Trace':'on'})}
            yield 'ReplayBasis'+name,spec(inputs,system,start,replay,['probe'])
            for k,(tag,switch,modes) in enumerate((
                    ('Grid','GridFP64',{'G0':'current','GH':'hamiltonian','GD':'density',
                                        'GHD':'both','G64':'always'}),
                    ('Basis','BasisReuse',{'W1':'W1','W0':'W0','W2':'W2'}))):
                for phase in (0,1):
                    opts={HISTORY:history}
                    if phase:
                        opts['scf.Adaptive.Trace']='on'
                    arms={key:case(base,{**opts,'scf.Adaptive.'+switch:mode}) for key,mode in modes.items()}
                    label=tag+name+('-D' if phase else '-1')
                    yield label,spec(inputs,system,start+2*k+phase+1,arms,['diag'] if phase else PAIR)


def tile_replays(root):
    """Repeat the exact NS7 probes with shared on-the-fly density tiles."""
    for name,trial in mixed_trials(root):
        if name.startswith('ReplayGrid-'):
            yield name.replace('ReplayGrid-','ReplayTiles-'),trial


def dna_pilot(root):
    """Use the previous V7 policy without reusing its imbalanced pilot order."""
    old=root.parent/'rtx5080_scf_v10_20261226'
    template = json.loads((old/'specs/PilotDNA-1.json').read_text())
    if digest(root/'inputs/DNA.dat')!=template['sha256'] or template['concurrent_k']!=1:
        raise ValueError('DNA input or k-point cap drift')
    for i,seed in enumerate(balanced_seeds(1305000,4),1):
        yield f'DNA-{i}',dict(template,seed=seed)


def register(root, tasks):
    directory = root/'specs'
    directory.mkdir(parents=True, exist_ok=True)
    for name, task in tasks:
        path = directory/(name+'.json')
        freeze(path, task)
        print(name, digest(path), *('/'.join(map(str, item)) for item in schedule(task)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument('--supplement',type=int,choices=[1,2,3])
    extra.add_argument('--mixed',action='store_true')
    extra.add_argument('--tiles',action='store_true')
    extra.add_argument('--dna',action='store_true')
    args = parser.parse_args()
    tasks = tile_replays(args.root) if args.tiles else mixed_trials(args.root) if args.mixed else dna_pilot(args.root) if args.dna else (
        supplemental(args.root,args.supplement) if args.supplement else basic(args.root/'inputs'))
    register(args.root,tasks)
