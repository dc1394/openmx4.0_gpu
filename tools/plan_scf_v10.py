#!/usr/bin/env python3
"""Freeze v10 conditions before a run. Never deduce a history from timings."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from benchmark_adaptive_scf import digest
from inputs_scf_v10 import geometry, kerker_factor
from report_scf_v7 import write_csv

AL, CU, SMALL = SYSTEMS = ('Al108k2T900', 'Cu64k2T450', 'Al32k2T300')
HISTORIES = (7, 9, 12, 15, 20, 30)
GRID = (AL, 'Al108k2T300', 'Al32k2', SMALL, CU, 'Al8k3', 'Al4k3', 'Al4k3T300',
        'Al4k3cold', 'Cu4k5', 'Cu4k7', 'Si64k2')
STRENGTHS = ('thermal', 'quarter', 'half', 'double', 'free', 'secant')
STANDARD = ('warm', 't1', 't2', 'diag')
PAIR = ('warm', 't1')
HISTORY = 'scf.Mixing.History'
START = 'scf.Mixing.StartPulay'
KERKER = 'scf.Kerker.factor'
SCREEN = 'scf.Adaptive.Screening.'
SCALE = SCREEN+'Scale'
# Measured automatic factors, printed to 12 fractional digits in the controls.
FACTORS = dict(zip(SYSTEMS, (1.827112335442, 1.253705518793, 1.218074890295)))


def freeze(path, value):
    text = json.dumps(value, indent=2, allow_nan=False)+'\n'
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f'{path} differs from frozen design')
    else:
        path.write_text(text)


def case(base, options=None, native=False):
    result = dict(base=base, options=options or {})
    if native:
        result['fp64'] = True
    return result


def spec(inputs, system, seed, cases, rounds=STANDARD, cpu=False):
    small = not system.startswith(('Al108', 'Al107', 'Al64', 'Cu108', 'Cu64', 'Na54',
                                   'Si64', 'Mg96', 'MgO64', 'Ge64', 'Fe64', 'DNA'))
    ranks = 4 if cpu or small else 18 if system == 'DNA' else 8
    result = dict(system=system, sha256=digest(inputs/(system+'.dat')), ranks=ranks,
                  small=small and not cpu, seed=seed, rounds=list(rounds), cases=cases)
    if cpu:
        result['cpu'] = True
    return result


def histories(i):
    return {f'{k}{h}': case(b, {HISTORY: h}) for h in HISTORIES
            for k, b in [('A','A5'), ('NS','NS')]}


def select_history(rows, prefix):
    candidates = [(row['N6'], row['history']) for row in rows
                  if row['phase']=='diag' and row['label'].startswith(prefix) and row['N6']]
    if not candidates:
        raise ValueError(f'no history reached 1e-6 for {prefix}')
    return min(candidates)[1]


def tune(history, factor):
    changes = [('P10', START, 10), ('P20', START, 20),
               ('Half', KERKER, .5*factor), ('Double', KERKER, 2*factor)]
    return {name:case('A5', {HISTORY:history, key:value}) for name,key,value in changes}


def get_rows(raw, tag):
    folder = raw/tag
    rows = json.loads((folder/'runs.json').read_text())
    design = json.loads((folder/'metadata.json').read_text())
    if ([[r['phase'], r['index'], r['label']] for r in rows] != design['order'] or
            any('error' in r for r in rows)):
        raise ValueError(f'incomplete records for {tag}')
    return rows


def select_control(hist, extra, factor):
    h = select_history(hist, 'A')
    pool = {**histories(0), **tune(h, factor)}
    # Ties: shorter history, earlier start, auto / half / double.
    def key(row):
        opts = pool[row['label']]['options']
        return row['N6'], opts[HISTORY], opts.get(START,5), opts.get(KERKER,0)
    eligible = [r for r in hist+extra if r['phase']=='diag' and r['N6'] and not r['label'].startswith('NS')]
    best = min(eligible, key=key)
    rates = [median(r['r'] for r in hist if r['label']==f'NS{n}' and r['phase'] in ('t1','t2'))
             for n in HISTORIES]
    ns = 7 if max(rates)-min(rates)<.1 else select_history(hist, 'NS')
    return dict(normal=pool[best['label']]['options'], N6=best['N6'], label=best['label'],
                screen={HISTORY:ns}, rate_range=max(rates)-min(rates))


def select_controls(raw):
    initial = {s:get_rows(raw,'Hist-'+s) for s in SYSTEMS}
    result = {s:select_control(initial[s],get_rows(raw,'Tune-'+s),FACTORS[s]) for s in SYSTEMS}
    totals = {}
    for h in HISTORIES:
        hits = [r['N6'] for s in SYSTEMS for r in initial[s] if r['phase']=='diag' and r['label']==f'A{h}']
        if all(hits):
            totals[h] = sum(hits)
    # Only compare settings measured in all three inputs. Half and double
    # correspond to the same relative factor, not the same absolute value.
    normal = {HISTORY:min(totals,key=lambda h:(totals[h], h))}
    relative = 1.
    if len({select_history(initial[s], 'A') for s in SYSTEMS})==1:
        h = select_history(initial[AL], 'A')
        for name, opt in tune(h, 1.).items():
            h6 = [r['N6'] for s in SYSTEMS for r in get_rows(raw,'Tune-'+s)
                  if r['phase']=='diag' and r['label']==name]
            if all(h6) and sum(h6)<min(totals.values()):
                normal = dict(opt['options'])
                relative = normal.pop(KERKER, 1.)
            if all(h6):
                totals[name]=sum(h6)
    result['common'] = dict(normal=normal, screen={HISTORY:7}, totals=totals,
                            relative_kerker=relative)
    return result


def settings(controls, inputs, system, shared=False):
    if not shared and system in controls:
        return controls[system]
    common = controls['common']
    normal = dict(common['normal'])
    relative = common['relative_kerker']
    if relative != 1.:
        normal[KERKER] = relative*kerker_factor((inputs/(system+'.dat')).read_text())
    return dict(normal=normal, screen=common['screen'])


def secants(v7):
    """p.10: independent median per ordinary traced job, then per system."""
    responses = {}
    with (v7/'checks/response.csv').open() as stream:
        for row in csv.DictReader(stream):
            responses[row['session'],row['job']]=row['nu_T_median']
    data = {s:[] for s in GRID}
    with (v7/'checks/secants-summary.csv').open() as stream:
        for row in csv.DictReader(stream):
            system = row['session'].split('-')[-1]
            job = row['job']
            if (system not in data or row['band']!='long' or not row['fit'] or
                    job.split('-')[-1] not in ('A5','A5V','A5T')):
                continue
            therm = 4*math.pi*float(responses[row['session'],job])
            k2 = therm*(float(row['fit'])-1)/(float(row['prior'])-1)
            if not 0 < k2 < math.inf:
                raise ValueError(f'invalid secant for {system}')
            data[system].append(k2)
    return {s:dict(count=len(v), secant=median(v)) for s,v in data.items()}


def experiment2(inputs, controls, v7):
    scales = secants(v7)
    for system in GRID:
        record = scales[system]
        record.update(geometry((inputs/(system+'.dat')).read_text()))
        ctl = settings(controls, inputs, system)
        conditions = {'A':case('A5',ctl['normal'])}
        for name in STRENGTHS:
            options = dict(ctl['screen'])
            if name in ('quarter','half','double'):
                options[SCALE] = {'quarter':.25, 'half':.5, 'double':2}[name]
            if name in ('free', 'secant'):
                options[SCREEN+'Fixed'] = record['free_k2' if name=='free' else 'secant']
            conditions[name] = case('NS',options)
        yield system, conditions, record


def choose_strength(raw):
    hits = {s:{r['label']:r['N6'] for r in get_rows(raw,'Sweep-'+s) if r['phase']=='diag'}
            for s in GRID}
    if any(set(row)!={'A',*STRENGTHS} for row in hits.values()):
        raise ValueError('missing diagnostic condition')
    totals = {k:sum(d[k] for d in hits.values()) if all(d[k] for d in hits.values()) else None
              for k in STRENGTHS}
    valid = [k for k in STRENGTHS if totals[k] is not None]
    if not valid:
        return dict(selected=None, totals=totals, N6=hits)
    best = min(valid,key=totals.get)
    selected = 'free' if 'free' in valid and totals['free']<=totals[best]+3 else best
    return dict(selected=selected, totals=totals, N6=hits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['hist', 'tune', 'control', 'sweep', 'choice'])
    p.add_argument('raw', type=Path)
    p.add_argument('root', type=Path)
    p.add_argument('--v7', type=Path)
    p.add_argument('--system', choices=SYSTEMS)
    args = p.parse_args()
    inputs, raw, root = args.raw/'inputs', args.raw/'runs', args.root
    specs = root/'specs'
    specs.mkdir(exist_ok=True, parents=True)
    if args.stage in ('hist','tune'):
        for i,system in enumerate(SYSTEMS):
            if args.system and args.system!=system:
                continue
            if args.stage=='hist':
                task = spec(inputs,system,26122601+i,histories(i))
            else:
                best = select_history(get_rows(raw,'Hist-'+system),'A')
                task = spec(inputs,system,26122611+i,tune(best,FACTORS[system]))
            freeze(specs/f'{args.stage.title()}-{system}.json', task)
    elif args.stage=='control':
        freeze(root/'controls.json',select_controls(raw))
    elif args.stage=='sweep':
        controls = json.loads((root/'controls.json').read_text())
        rows = []
        for i,(name, tests, row) in enumerate(experiment2(inputs,controls,args.v7)):
            freeze(specs/f'Sweep-{name}.json',spec(inputs,name,26122621+i,tests))
            rows.append(dict(system=name,**row))
        write_csv(root/'strengths.csv',rows)
    elif args.stage=='choice':
        freeze(root/'choice.json',choose_strength(raw))


if __name__=='__main__':
    main()
