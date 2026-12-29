#!/usr/bin/env python3
"""Balanced DNA pilot. Keep telemetry and PMPI waiting separate from wall time."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

from benchmark_adaptive_scf import digest
from report_scf_v7 import unpack, write_csv
from report_scf_v10 import dna_contrasts, dump, load, manifest, one, only, paired
from study_scf_v13 import plan_pairs


FIELDS=('timestamp','uuid','clocks.current.sm','clocks.current.memory','power.draw',
        'temperature.gpu','memory.used','utilization.gpu')


def measure(destination, command):
    """Use one monitor throughout the launch, including warm-up."""
    with destination.open('x') as log:
        p=subprocess.Popen(['nvidia-smi','--query-gpu='+','.join(FIELDS),
                            '--format=csv,noheader,nounits','--loop-ms=1000'],stdout=log)
        try:
            code=subprocess.run(command).returncode
            if p.poll() is not None:
                raise RuntimeError('nvidia-smi stopped during DNA')
            return code
        finally:
            p.terminate()
            p.wait()


def reference(root, v7, meta):
    for path,sha in manifest(root/'launch/references-dna.sha256').items():
        if digest(v7/path)!=sha:
            raise ValueError('modified DNA reference')
    folder=v7/'sessions/Cost-DNA'
    old=load(folder/'metadata.json')
    ref=one(unpack(folder/'runs.json.gz'),label='fp64')
    if not ref['converged'] or ref['fp32_solve'] or ref['stress']:
        raise ValueError('invalid DNA reference')
    for entry in meta.values():
        spec=entry['spec']
        if spec['system']!='DNA':
            continue
        if (old['sha256']!=spec['sha256'] or old['materials']!=entry['materials'] or
                spec['concurrent_k']!=1 or spec['ranks']!=18):
            raise ValueError('DNA configuration mismatch')
    return dict(ref,session='v7/Cost-DNA',job='-01-fp64')


def profile(directory, row):
    waits=[]
    end=0.
    for rank in range(row['ranks']):
        path=directory/('mpi-wait.'+str(rank))
        i,stop,w,wn,b,bn,r,rn=map(int,path.read_text().split())
        if i!=rank or min(w,wn,b,bn,r,rn)<0 or not b:
            raise ValueError('incomplete PMPI profile')
        end=max(end,stop/1e9)
        waits.append(dict(rank=i,stop_ns=stop,wait_calls=w,wait_s=wn/1e9,
                          barrier_calls=b,barrier_s=bn/1e9,recv_calls=r,recv_s=rn/1e9,
                          sha256=digest(path)))
    start=(directory/'input.dat').stat().st_mtime
    csvpath=directory.parents[2]/'logs'/(row['session']+'.csv')
    samples=[]
    with csvpath.open() as f:
        for record in csv.reader(f,skipinitialspace=True):
            if len(record)!=len(FIELDS):
                raise ValueError('bad sample')
            ts=datetime.strptime(record[0],'%Y/%m/%d %H:%M:%S.%f')
            t=ts.replace(tzinfo=timezone(timedelta(hours=9))).timestamp()
            if start<=t<=end:
                series=list(map(float,record[2:]))
                if not all(math.isfinite(x) and x>=0 for x in series):
                    raise ValueError('invalid GPU sample')
                samples.append([t,record[1],*series])
    if (end<=start or len(samples)<.8*(end-start) or not samples or
            len({x[1] for x in samples})!=1):
        raise ValueError('incomplete DNA monitoring')
    row.update(pmpi=waits,telemetry=samples,gpu_log_sha256=digest(csvpath))


def pilot(root, rows, meta):
    batch=only(rows,system='DNA')
    if not batch:
        return
    pairs=paired(batch,meta,('A','V7'))
    if not pairs:
        return
    report=[]
    waits=[]
    for r in batch:
        keys=dict(session=r['session'],job=r['job'])
        values=r['telemetry']
        rec=dict(**keys,samples=len(values),gpu=values[0][1],fallback=r['workspace_warnings'])
        for idx,key in enumerate(('sm_MHz','mem_MHz','power_W','temperature_C','memory_MiB','gpu_pct'),2):
            a=[v[idx] for v in values]
            rec[key+'_mean']=mean(a)
            rec[key+'_min']=min(a)
            rec[key+'_max']=max(a)
        report.append(rec)
        waits.extend(dict(**keys,**m) for m in r['pmpi'])
    write_csv(root/'dna-waits.csv',waits)
    write_csv(root/'dna-gpu.csv',report)
    write_csv(root/'dna-pairs.csv',dna_contrasts(pairs))
    if len(pairs)==4:
        if sum(a['index']<b['index'] for a,b in pairs)!=2:
            raise ValueError('unbalanced DNA pilot')
        fallback=any(r['workspace_warnings'] for r in batch)
        sizing=plan_pairs('DNA',[(a['wall_s'],b['wall_s']) for a,b in pairs],fallback=fallback)
        if not all(r['accepted'] for r in batch):
            sizing.update(hold=True,planned=None,invalid=True)
        dump(root/'dna-pilot.json',sizing)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path)
    p.add_argument('command',nargs=argparse.REMAINDER)
    args=p.parse_args()
    sys.exit(measure(args.csv,args.command))
