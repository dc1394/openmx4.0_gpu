#!/usr/bin/env python3
"""Apply the frozen residual definition to old records, apart from prospective trials."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median

from benchmark_adaptive_scf import digest
from benchmark_scf_v10 import metrics
from report_scf_v7 import pack, stop_record, unpack, write_csv


def v7(folder):
    session = None
    with (folder/'jobs.csv').open() as stream:
        for row in csv.DictReader(stream):
            if session != row['session']:
                session = row['session']
                traces = unpack(folder/'sessions'/session/'steps.json.gz')
            name = f"{int(row['round']):03d}-{row['label']}"
            trajectory = traces[name]
            if len(trajectory)!=int(row['steps']):
                raise ValueError(f'{session}/{name} step count')
            norms = [float(d['NormRD']) for d in trajectory]
            energy = [abs(float(d['dUele'])) for d in trajectory]
            criterion = float(row['criterion'])
            # The printed norm belongs to the density after the decision.
            # Printed dUele is rounded, so these are descriptive counts only.
            hits = [i+1 for i,du in enumerate(energy) if i and du<criterion and norms[i-1]**2<10*criterion]
            yield dict(session=session, job=name, system=row['system'], label=row['label'], phase=row['phase'],
                       converged=row['converged'], steps=row['steps'], M=row['M'], F=row['F'],
                       start=row['start'], history=row['history'], wall_s=row['wall_s'],
                       last_residual=row['last_residual'], printed_stop_candidates=' '.join(map(str,hits)),
                       **metrics(norms,int(row['start'])))


def magnetic(raw, root):
    """Retain the interrupted fourth launch, excluded from replication estimates."""
    trace = {}
    sessions = sorted(raw.glob('verifyFe*/Fe64k2max360'))+[raw/'controlsFe'/'Fe64k2max360']
    for folder in sessions:
        session = folder.parent.name
        rows = json.loads((folder/'runs.json').read_text())
        for row in rows:
            label = row['label']
            job = f"{row['round']:03d}-{label}"
            path = folder/job/'log'
            log = path.read_text(errors='replace')
            stop = stop_record(log,row)
            norms = [float(x) for x in re.findall(r'<DFT> +NormRD += *(\S+)', log)]
            spin = [float(x) for x in re.findall(r'<DFT> +Total Spin Moment \(muB\) = *(\S+)', log)]
            if len(norms)!=row['steps'] or len(spin)!=len(norms):
                raise ValueError(f'{path}: step count {len(norms)} / {len(spin)}')
            target = 139.468359733
            deviations = [i for i,x in enumerate(spin) if abs(x-target)>1.e-4]
            stable = 1 if not deviations else deviations[-1]+2
            channels = [list(map(float,r)) for r in re.findall(
                r'<adaptive_scf> mix=K step=(\d+) .*? r=(\S+) .*? r_m=(\S+)',log)]
            trace[session+'/'+job] = dict(norms=norms, spin=spin, response=channels)
            yield dict(session=session, job=job, label=label, round=row['round'],
                       include=session!='verifyFe-04' and session!='controlsFe' and row['round']>=0,
                       steps=row['steps'], converged=row['converged'], accepted=row['accepted'],
                       first=row.get('first'), total_spin=spin[-1], stable_from=stable if stable<=len(spin) else None,
                       **stop, **metrics(norms,5), sha256=digest(path))
    pack(root/'old-fe-steps.json.gz',trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('v7','raw_fe','root'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    rows=list(v7(args.v7))
    write_csv(args.root/'v7-metrics.csv',rows)
    for system in ('Al108k2T900','Al32k2T300','Cu64k2T450'):
        for label in ('A5','NS','L9-5','NSL9'):
            records=[r for r in rows if r['session'] in ('Auto-'+system,'Hold-'+system) and
                     r['phase']=='timed' and r['label']==label]
            if records:
                print(system,label,len(records),median(r['r'] for r in records),
                      [r['N6'] for r in records],[r['N8'] for r in records])
    old=list(magnetic(args.raw_fe,args.root))
    write_csv(args.root/'old-fe.csv',old)
    for label in ('baselineP2','K0S','K2R','K2RS','K2S','K2S-5'):
        group=[r for r in old if r['include'] and r['label']==label]
        print(label,len(group),*[median(r[k] for r in group if r[k]!=None)
                                 if any(r[k]!=None for r in group) else None
                                 for k in ('steps','N6','N8','r','last_residual','stable_from')])


if __name__=='__main__':
    main()
