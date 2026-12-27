#!/usr/bin/env python3
"""Prepare the independent v10 comparisons and references, without running them."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics as st

from inputs_scf_v10 import geometry
from plan_scf_v10 import (AL, CU, SMALL, SYSTEMS, GRID, HISTORY, SCREEN, SCALE, PAIR,
                          case, freeze, get_rows, settings, spec)
from validate_scf_v7 import sample_size

FE = 'Fe64k2max360'
SI = 'Si64k2'
TRACE = 'scf.Adaptive.Trace'
MAXITER = 'scf.maxIter'
CRIT = 'scf.criterion'
V7 = {'scf.Adaptive.AutoPath.S1': .8848852185756099,
      'scf.Adaptive.AutoPath.S2': .9133251924883112}
CPU_EXTRA = ('Cu32k2T450', 'Al16k2T600', 'Na54k2T300', 'Ge64k2T600')
NONMETAL = (SI, 'Ge64k2T600', 'MgO64k2T600')
MODES = ('Cpu', 'Native', 'Mixed')


def load(path):
    return json.loads(path.read_text())


def arm_pair(ctl, native=False):
    return {'A': case('A5', ctl['normal'], native),
            'NS': case('NS', ctl['screen'], native)}


def series(inputs, controls, mode):
    """Independent pilots, diagnostics, then confirmation starts (PDF pp.19-21)."""
    seed = 26122700 + 100*MODES.index(mode)
    cpu = mode == 'Cpu'
    native = mode == 'Native'
    for system in SYSTEMS if cpu else (AL, CU):
        ctl = settings(controls, inputs, system)
        main = arm_pair(ctl, native)
        if system == AL:
            for i in range(1, 4):
                yield f'Pilot{mode}-{i}', spec(inputs, system, seed+i, main, PAIR, cpu)
        arms = dict(main)
        if native or (not cpu and system == AL):
            arms['H7'] = case('A5', {HISTORY: 7}, native)
        if mode == 'Mixed' and system == AL:
            arms['K0S'] = case('K0S-5', ctl['screen'])
        base = seed+10*(1+SYSTEMS.index(system))
        name = f'{mode}-{system}'
        yield f'{name}-D', spec(inputs, system, base, arms, ['diag'], cpu)
        count = 2 if mode == 'Mixed' and system == CU else 4
        for i in range(1, count+1):
            yield f'{name}-{i}', spec(inputs, system, base+i, arms, PAIR, cpu)
    if mode == 'Mixed':
        # The 180-step replay is the original h=7 condition, not the tuned arm.
        yield 'Extended-'+CU, spec(inputs, CU, seed+41,
                                   {'H7': case('A5', {HISTORY: 7, MAXITER: 180})}, PAIR)
    if cpu:
        ns = controls[AL]['screen']
        yield 'Combined-'+AL, spec(inputs, AL, seed+41,
                                   {'NS': case('NS', ns), 'K0S': case('K0S-5', ns)},
                                   [*PAIR, 'diag'], True)
        yield from overhead(inputs)


def overhead(inputs):
    # This measurement on the Si64 probe is independent of the history sweep.
    for i in range(1,5):
        yield f'Overhead-{i}', spec(inputs, SI, 26122742+i,
                                    {'A': case('A5'), 'NS': case('NS')},
                                    [*PAIR,'diag'] if i==1 else PAIR, True)


def power_design(differences, mean_control, dna=False):
    from scipy.stats import chi2
    n = len(differences)
    if n != (4 if dna else 3) or mean_control <= 0:
        raise ValueError('wrong pilot size or missing control time')
    sd = st.stdev(differences)
    upper = sd/mean_control*math.sqrt((n-1)/chi2.ppf(.2, n-1))
    alpha = .025 if dna else .05/3
    gap = .004 if dna else .05
    planned = sample_size(upper, gap, alpha)
    return dict(n=n, mean_control=mean_control, differences_s=differences, sd_s=sd,
                sd_fraction=sd/mean_control, upper_fraction=upper, gap=gap, alpha=alpha,
                planned=planned, hold=(sd/mean_control > .0025 if dna else
                                       planned is None or planned > 4))


def pilots(raw, mode):
    lhs, rhs = [], []
    dna = mode == 'DNA'
    for i in range(1, 5 if dna else 4):
        rows = get_rows(raw, f'Pilot{mode}-{i}')
        x, = [row for row in rows if row['phase']=='t1' and row['label']=='A']
        y, = [row for row in rows if row['phase']=='t1' and row['label']==('V7' if dna else 'NS')]
        if not all(row['converged'] for row in rows):
            raise ValueError('unconverged pilot')
        lhs.append(x['wall_s'])
        rhs.append(y['wall_s'])
    result = power_design([y-x for x, y in zip(lhs, rhs)], st.mean(lhs), dna)
    if dna:
        result['alternatives'] = {
            str(delay):sample_size(result['upper_fraction'], .005-delay, .025)
            for delay in (.0005,.001,.002)}
    return result


def iron(inputs):
    arms = {label:case(base, {HISTORY:12, 'scf.Mixing.EveryPulay':2 if label=='A2' else 1}, True)
            for label, base in [('A1','A5'), ('A2','A5'), ('NS','NS'), ('K0S','K0S-5'),
                                ('K2R','K2R'), ('K2RS','K2RS'), ('K2S','K2S')]}
    trace = {name:case(arm['base'], {**arm['options'], TRACE:'on'}, True)
             for name,arm in arms.items()}
    yield 'Iron-D', spec(inputs, FE, 26123000, trace, ['diag'])
    for i in range(1,4):
        yield f'Iron-{i}', spec(inputs, FE, 26123000+i, arms, PAIR)


def reference(inputs, system, ctl, level=1):
    """Keep the ordinary reference and any failed strict attempts."""
    limit = 360 if system==FE else 180
    history = {HISTORY:12} if system == FE else ctl['screen']
    options = {**history, MAXITER:limit, CRIT:'1e-'+str(10+level)}
    if system in NONMETAL:
        strict = case('A5', options, True)
    elif level <= 2:
        strict = case('NS', options, True)
    elif system == FE:
        strict = case(('K2RS','K2S','K0R')[level-3], options, True)
    else:
        strict = case('NS', {**options, SCREEN+'FreeElectron':'on',
                             **valence(inputs, system)}, True)
    result = {'Strict':strict}
    if level==1:
        # Native-{Al108,Cu64}-* already contain four h=7 controls.
        if system not in (AL, CU):
            result['H7' if system!=FE else 'A1'] = case('A5', {}, True)
    return result


def valence(inputs, system):
    state = geometry((inputs/(system+'.dat')).read_text())
    return ({SCREEN+'Electrons': state['model_electrons']}
            if state['model_electrons'] != state['electrons'] else {})


def screening(inputs, system, strength, secants=None):
    if strength == 'free':
        return {SCREEN+'FreeElectron':'on', **valence(inputs,system)}
    if strength == 'secant':
        if not secants or system not in secants:
            raise ValueError('need a separate ordinary-width trace for '+system)
        return {SCREEN+'Fixed':secants[system]}
    return {} if strength == 'thermal' else {SCALE:{'quarter':.25,'half':.5,'double':2}[strength]}


def prospective(inputs, root, controls):
    choice = load(root/'choice.json')['selected'] or 'free'
    secants = load(root/'prospective-secants.json') if choice=='secant' else {}
    for i, row in enumerate(registrations(root)):
        system = row['system']
        ctl = settings(controls, inputs, system, shared=True)
        common = ctl['normal']
        options = screening(inputs, system, choice, secants)
        rule = {**common, **options, **valence(inputs,system), SCREEN+'Rule':'on'}
        pair = {'A':case('A5',common), 'Rule':case('NS',rule)}
        if row['group'] == 'panel':
            yield 'Panel-'+system, spec(inputs, system, 26123300+i, pair, [*PAIR,'diag'])
        else:
            # Identical history, start and Kerker factor for the four policies.
            arms = {**pair, 'NS':case('NS',{**common, **options}),
                    'V7':case('Auto5',{**common, **V7})}
            yield 'Blind-'+system, spec(inputs, system, 26123300+i, arms)
            if system in CPU_EXTRA:
                yield 'Check-'+system, spec(inputs, system, 26123400+i, pair, [*PAIR,'diag'], True)


def registrations(root):
    with (root/'registration.csv').open() as stream:
        return list(csv.DictReader(stream))


def replay_dense(root, systems, level=1):
    """Repeat the whole block when a requested GPU eigensolve used the CPU.

    Keep the unmodified inputs, random seed, rank count and every original
    result. "small" requests the same dense cutoff used by the small probes.
    """
    for system in systems:
        tags=[(f'Ref{level}',f'Ref{level}-GPU')]
        if level==1:
            tags.extend([('Blind','Replay'),('Trace','Trace-GPU')])
        for old,new in tags:
            name=f'{old}-{system}'
            raw=load(root/'specs'/(name+'.json'))
            if raw['small'] or raw.get('cpu') or raw['system']!=system:
                raise ValueError('expected a GPU request with the default dense cutoff')
            yield f'{new}-{system}',dict(raw,small=True,replay_of=name)


def direction(inputs,root,controls):
    """Exploratory slab check only. Do not modify the selection rule or its test."""
    from diagnose_scf_v7 import secants
    from report_scf_v7 import unpack
    with (root/'response-bands.csv').open() as stream:
        fits={r['system']:r for r in csv.DictReader(stream) if r['band']=='long'}
    for i,name in enumerate(('Al24slabk2T600','Al64k2T600')):
        long=fits[name]
        probe=unpack(root/'sessions'/('Trace-'+name+'.json.gz'))
        events=probe['timelines']['trace-A']
        first=next(d for d in secants(events) if d['band']=='long' and d['fit'] is not None)
        if first['step']!=5 or first['prior']<=1 or first['fit']<=1:
            raise ValueError('invalid first secant')
        thermal=4*math.pi*float(events[4]['step']['nu_T'])
        early=thermal*(first['fit']-1)/(first['prior']-1)
        late=float(long['estimate'])
        if not 0<early<math.inf or not 0<late<math.inf:
            raise ValueError('invalid estimated strength')
        common=settings(controls,inputs,name,shared=True)['normal']
        arms={'A':case('A5',common),
              'Free':case('NS',{**common,SCREEN+'FreeElectron':'on'}),
              'Early':case('NS',{**common,SCREEN+'Fixed':early}),
              'Full':case('NS',{**common,SCREEN+'Fixed':late})}
        yield 'Direction-'+name,spec(inputs,name,26127000+i,arms,[*PAIR,'diag'])


def confirmation(raw, inputs, controls):
    """Only try reducing confirmation if mixed precision actually got below 1e-8."""
    for i,system in enumerate((AL,CU)):
        folder = raw/('Mixed-'+system+'-D')
        ns, = [r for r in get_rows(raw, folder.name) if r['label']=='NS']
        log = (folder/'diag-NS/log').read_text()
        norms = [float(v) for v in re.findall(r'<DFT> +NormRD += *(\S+)', log)]
        if (len(norms) != ns['steps'] or not ns['M'] or min(norms[:ns['M']])>1e-8 or
                not sum(int(p['five']) for p in ns['products'])):
            continue
        opts = controls[system]['screen']
        arms = {'NS':case('NS',opts),
                'Guard':case('NS',{**opts,'scf.Adaptive.ConfirmResidual':'on'}),
                'H2':case('NS',{**opts,'scf.Adaptive.ConfirmHorizon':2})}
        yield 'Short-'+system, spec(inputs,system,26123500+i,arms,['warm','t1','t2'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=[*MODES,'iron','ref','blind','power','short','trace','overhead','replay','direction'])
    p.add_argument('raw', type=Path)
    p.add_argument('root', type=Path)
    p.add_argument('--mode', choices=[*MODES,'DNA'])
    p.add_argument('--level', type=int, default=1, choices=range(1,6))
    p.add_argument('--systems', nargs='+')
    args = p.parse_args()
    root, raw, inputs = args.root, args.raw/'runs', args.raw/'inputs'
    if args.stage=='power':
        design = pilots(raw, args.mode)
        freeze(root/f'pilot-{args.mode}.json',design)
        print(design)
        return
    controls = None
    if args.stage not in ('iron','overhead','ref'):
        controls = load(root/'controls.json')
    if args.stage in MODES:
        tasks = series(inputs, controls, args.stage)
    elif args.stage=='iron':
        tasks = iron(inputs)
    elif args.stage=='overhead':
        tasks = overhead(inputs)
    elif args.stage=='blind':
        tasks = prospective(inputs,root,controls)
    elif args.stage=='direction':
        tasks = direction(inputs,root,controls)
    elif args.stage=='replay':
        if not args.systems:
            p.error('specify the affected systems')
        tasks = replay_dense(root,args.systems,args.level)
    elif args.stage=='short':
        tasks = confirmation(raw,inputs,controls)
    else:
        systems = list(dict.fromkeys([*GRID, *(r['system'] for r in registrations(root)), FE]))
        tasks = []
        for i, system in enumerate(systems):
            if args.systems and system not in args.systems:
                continue
            if args.stage=='ref':
                tag = f'Ref{args.level}-'+system
                # Only the three tuned inputs can have an NS history other than 7.
                ctl = (load(root/'controls.json')[system] if system in SYSTEMS
                       else {'screen':{HISTORY:7}})
                cases = reference(inputs,system,ctl,args.level)
                task = spec(inputs,system,26124000+100*args.level+i,cases,['ref'])
            else:
                tag = 'Trace-'+system
                opts = settings(controls,inputs,system,shared=True)['normal']
                task = spec(inputs,system,26126000+i,{'A':case('A5T',opts)},['trace'])
            tasks.append((tag,task))
    for name, task in tasks:
        freeze(root/'specs'/(name+'.json'), task)
        print(name)


if __name__=='__main__':
    main()
