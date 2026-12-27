#!/usr/bin/env python3
"""Separate evidence and decisions for v10 DNA, retaining the v7 hold."""
import argparse
from pathlib import Path

from benchmark_adaptive_scf import digest
from design_scf_v10 import MAXITER, V7, load
from harvest_scf_v10 import memory_report
from plan_scf_v10 import PAIR, SCREEN, SCALE, case, freeze, get_rows, spec
from report_scf_v7 import unpack, write_csv
from report_scf_v10 import one


def past(raw, v7, root):
    records = []
    for i in range(1,29):
        tag=f'V{i:02d}-DNA'
        prior=unpack(v7/'sessions'/tag/'runs.json.gz')
        for label in ('A5','Auto5'):
            row=one(prior,label=label,round=0)
            path=raw/'runs'/tag/('000-'+label)/'log'
            if digest(path)!=row['log_sha256']:
                raise ValueError('old DNA log drift')
            report=memory_report(path.read_text(errors='replace'))
            records.append(dict(session=tag,label=label,**report,wall_s=row['wall_s'],
                                diagonalization_s=row['diagonalization_s'],mixing_s=row['mixing_s'],
                                peak_device_MiB=row['peak_device_MiB']))
    write_csv(root/'v7-dna-memory.csv',records)
    print(len(records),'old timed jobs,',sum(r['workspace_warnings']>0 for r in records),'with warnings')


def jobs(inputs,root,action,raw):
    ordinary=case('A5')
    old={'A':ordinary, 'V7':case('Auto5',V7)}
    if action=='rule':
        variant=load(root/'choice.json')['selected']
        opt={SCREEN+'Rule':'on'}
        if variant=='free':
            opt[SCREEN+'FreeElectron']='on'
        elif variant in ('quarter','half','double'):
            opt[SCALE]={'quarter':.25,'half':.5,'double':2}[variant]
        elif variant!='thermal':
            raise ValueError('no prospective choice for DNA')
        for i in range(1,5):
            yield f'RuleDNA-{i}', spec(inputs,'DNA',26128000+i,
                                       {'A':ordinary,'Rule':case('NS',opt)},PAIR)
    elif action=='check':
        yield 'CheckDNA',spec(inputs,'DNA',26128100,old,['t1'])
    elif action=='memory':
        # First SCF, subsequent mixed steps and mandatory final native step.
        task=spec(inputs,'DNA',26128101,{'A':case('A5',{MAXITER:12})},['memory'])
        task.update(concurrent_k=1)
        yield 'MemoryDNA',task
    elif action=='pilot':
        get_rows(raw,'MemoryDNA')
        log=(raw/'MemoryDNA/memory-A/log').read_text(errors='replace')
        status=memory_report(log)
        if status['workspace_warnings'] or status['band_concurrency']!='1':
            raise ValueError(f'memory check failed: {status}')
        for i in range(1,5):
            task=spec(inputs,'DNA',26128200+i,old,PAIR)
            task.update(concurrent_k=1)
            yield f'PilotDNA-{i}',task
    elif action=='confirm':
        plan=load(root/'pilot-DNA.json')
        if plan['hold'] or not plan['planned']:
            raise ValueError('DNA is on hold')
        for i in range(1,5):
            folder=raw/f'PilotDNA-{i}'
            for job in get_rows(raw,folder.name):
                path=folder/(job['phase']+'-'+job['label'])/'log'
                if memory_report(path.read_text(errors='replace'))['workspace_warnings']:
                    raise ValueError(f'workspace fallback in {path}')
        for i in range(1,plan['planned']+1):
            task=spec(inputs,'DNA',26128300+i,old,PAIR)
            task.update(concurrent_k=1)
            yield f'ConfirmDNA-{i:02d}',task


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['past','rule','check','memory','pilot','confirm'])
    p.add_argument('work',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--v7',type=Path)
    args=p.parse_args()
    if args.stage=='past':
        past(args.work,args.v7,args.root)
    else:
        for name,task in jobs(args.work/'inputs',args.root,args.stage,args.work/'runs'):
            freeze(args.root/'specs'/(name+'.json'),task)
            print(name)


if __name__=='__main__':
    main()
