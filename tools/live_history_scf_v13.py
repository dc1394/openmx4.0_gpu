#!/usr/bin/env python3
"""One-trajectory DIISK storage sensitivity checks; never pool with timed pairs."""
import argparse
import math
from pathlib import Path
import re
from statistics import median

import numpy as np

from benchmark_adaptive_scf import digest, differences, solver_input
from benchmark_scf_v10 import prepare
from design_scf_v10 import load
from dna_scf_v13 import reference as dna_reference
from harvest_scf_v10 import rank_records
from plan_scf_v10 import freeze
from report_scf_v7 import pack, unpack, write_csv
from report_scf_v10 import good_spin, manifest, one
from report_scf_v13 import acceptable, strict


def designs(root):
    for name,session,label in [('Fe64','Iron-01','NS'),('DNA','DNA-1','A')]:
        original=load(root/'specs'/(session+'.json'))
        for storage in ('raw','fp64','fp32'):
            nameplate=f'{name}-{storage}'
            yield nameplate,dict(original,rounds=['test'],cases={storage:original['cases'][label]})


def register(root,binary):
    folder=root/'history'
    files=manifest(root/'launch'/f'binaries-{binary}.sha256')
    trials=dict(designs(root))
    for name,spec in trials.items():
        freeze(folder/f'{name}.json',spec)
    freeze(folder/'registration.json',dict(binary=binary,files=files,trials=list(trials),
           specs={name:digest(folder/f'{name}.json') for name in trials}))
    for name,spec in trials.items():
        print(name,spec['system'],spec['ranks'],next(iter(spec['cases'])))


def read_sample(directory,spec):
    meta=load(directory/'metadata.json')
    row,=load(directory/'runs.json')
    storage,=spec['cases']
    if (meta['spec']!=spec or row['label']!=storage or row['phase']!='test' or
            'SCF_TEST_V13_HISTORY='+storage not in ' '.join(meta['command'])):
        raise ValueError('wrong history launch')
    record=dict(metadata=meta,trial=row)
    if 'error' in row:
        return record
    job=directory/('test-'+storage)
    if any(digest(job/key)!=row[key+'_sha256'] for key in ('input.dat','log','probe.out')):
        raise ValueError('history output changed')
    log=(job/'log').read_text(errors='replace')
    ranks=spec['ranks']
    record.update(bindings=rank_records(job,ranks,row['env']),input=(job/'input.dat').read_text(),
                  force_update='Force calculation' in log.rsplit(' steps (limit ',1)[-1],
                  gpu_solves=len(re.findall(r'<Band>\s+Solving the eigenvalue problem \(GPU-accelerated\)',log)),
                  samples=[(job/f'history.{i}.log').read_text().splitlines() for i in range(ranks)])
    return record


def diagnostics(record):
    trial=record['trial']
    ranks=record['samples']
    steps=trial['steps']-trial['start']+1
    nspin=2 if record['metadata']['spec']['system']!='DNA' else 1
    expected=steps+int(record.get('force_update',False))
    if (len(ranks)!=record['metadata']['spec']['ranks'] or steps<1 or any(len(t)!=expected for t in ranks)):
        raise ValueError('missing history trial records')
    for offset,group in enumerate(zip(*ranks,strict=True)):
        samples=[x.split() for x in group]
        it,n,_,_,_,reset=map(int,samples[0][:6])
        if not 0<n<=trial['history'] or reset not in (0,1):
            raise ValueError('invalid live history')
        totals=[0.,0.,0.,0.,0.]
        for rank,fields in enumerate(samples):
            j,size,points,spins,payload,rebase=map(int,fields[:6])
            error,norm,peak=map(float,fields[6:9])
            if ((j,size,rebase,spins)!=(it,n,reset,nspin) or points<0 or payload<0 or
                    len(fields)!=(9 if rank else 9+n*n) or
                    any(v<0 or not math.isfinite(v) for v in (error,norm,peak))):
                raise ValueError('inconsistent rank sample')
            totals[0]+=points
            totals[1]+=payload
            totals[2]+=error
            totals[3]+=norm
            totals[4]=max(totals[4],peak)
        if totals[0]!=math.prod(trial['grid']):
            raise ValueError('wrong number of grid points')
        gram=np.array(samples[0][9:],dtype=float).reshape(n,n)
        if not np.all(np.isfinite(gram)) or not np.allclose(gram,gram.T,atol=1e-16,rtol=1e-10):
            raise ValueError('invalid Gram matrix')
        if offset==steps:
            # The final density update for forces repeats the last iteration.
            # Include its cost but not its history rebuild in SCF statistics.
            if reset!=1 or any(s[-1].split()[:5]!=s[-2].split()[:5] for s in ranks):
                raise ValueError('unexpected force-stage history sample')
            continue
        cond=float(np.linalg.cond(gram))
        # Postprocessing only. Separate changing residual magnitudes from
        # dependence between directions in the unmodified Gram matrix.
        scaled=None
        if np.all(gram.diagonal()>0):
            d=np.sqrt(gram.diagonal())
            scaled=float(np.linalg.cond(gram/d[:,None]/d[None,:]))
        yield dict(step=trial['start']+offset,iteration=it,active=n,reset=reset,
                   payload_MiB=totals[1]/2**20,condition=cond,scaled_condition=scaled,peak=totals[4],
                   relative=math.sqrt(totals[2]/totals[3]) if totals[3] else 0.)


def payload_bytes(label,grid,history,spins,ranks):
    """Allocated history only. Exclude scratch and the existing working arrays."""
    if label not in ('raw','fp64','fp32') or min(history,spins,ranks,*grid)<=0:
        raise ValueError('invalid history storage parameters')
    size=math.prod(grid)
    # Both density and residual, each in separate real and imaginary arrays.
    # Each FP32 difference also has a double normalization factor per rank.
    per_difference=4*size+8*ranks if label=='fp32' else 8*size
    return 4*spins*(8*size+(history-1)*per_difference)


def analyse(root,work=None):
    folder=root/'history'
    plan=load(folder/'registration.json')
    tag=plan['binary']
    prefix=f'bin/{tag}/'
    files=manifest(root/'launch'/f'binaries-{tag}.sha256')
    if files!=plan['files'] or plan['trials']!=list(dict(designs(root))):
        raise ValueError('changed trial plan')
    rows=[]
    gram=[]
    for name,spec in designs(root):
        path=folder/(name+'.json.gz')
        if work and (work/'history'/name/'runs.json').is_file():
            raw=read_sample(work/'history'/name,spec)
            if path.exists() and unpack(path)!=raw:
                raise ValueError('different trial archive')
            pack(path,raw)
        if not path.exists():
            continue
        data=unpack(path)
        m,t=data['metadata'],data['trial']
        libraries={k.removeprefix(prefix+'lib/'):v for k,v in files.items() if k.startswith(prefix+'lib/')}
        if (m['spec']!=spec or m['spec_sha256']!=plan['specs'][name] or
                m['binary']!=files[prefix+'openmx'] or m['libraries']!=libraries or not libraries):
            raise ValueError('history trial identity changed')
        if 'error' in t:
            rows.append(dict(name=name,error=t['error'],passed=False))
            continue
        original=root/'inputs'/(spec['system']+'.dat')
        mode,text,env=prepare(original.read_text(),spec['cases'][t['label']],'test',False)
        if (digest(original)!=spec['sha256'] or data['input']!=solver_input(mode,text,False)
                or t['env']!=env or len(data['bindings'])!=spec['ranks']):
            raise ValueError('inconsistent history input or bindings')
        iron=spec['system']!='DNA'
        if iron:
            src='sessions/Ref2-Fe64k2max360.json.gz'
            old=root.parent/'rtx5080_scf_v10_20261226'/src
            ref=unpack(old)
            expected=manifest(root/'launch/references.sha256')|manifest(root/'launch/references-extra.sha256')
            if digest(old)!=expected[src] or m['materials']!=ref['meta']['materials']:
                raise ValueError('wrong Fe64 reference')
            target=load(root/'iron-target.json')
            ref=one(ref['rows'],job='ref-Strict')
            if not strict(ref,target):
                raise ValueError('unqualified Fe64 reference')
        else:
            ref=dna_reference(root,root.parent/'rtx5080_scf_v7_20261224',{name:m})
        delta=differences(t,ref)
        samples=list(diagnostics(data))
        expected=payload_bytes(t['label'],t['grid'],t['history'],2 if iron else 1,spec['ranks'])
        if any(x['payload_MiB']!=expected/2**20 for x in samples):
            raise ValueError('inconsistent history storage size')
        counts,=t['products']
        counts={key:int(value) for key,value in counts.items()}
        route_ok=not any(counts.values()) if iron else (
            not counts['four'] and not counts['seven'] and counts['five']>0
            and counts['corrections']==2*counts['five'] and not counts['failed'] and t['F']>=1)
        gram.extend(dict(name=name,**x) for x in samples)
        cond=[x['condition'] for x in samples]
        scaled=[x['scaled_condition'] for x in samples if x['scaled_condition'] is not None]
        passed=(route_ok and t['converged'] and acceptable(delta,stress=iron) and (not iron or good_spin(t,target))
                and data['gpu_solves']==t['steps'] and t['N6'] is not None)
        rows.append(dict(name=name,steps=t['steps'],N6=t['N6'],wall_s=t['wall_s'],mixing_s=t['mixing_s'],
                         peak_rss_MiB=t['peak_group_rss_MiB'],gpu_MiB=t['peak_device_MiB'],
                         payload_MiB=samples[0]['payload_MiB'],resets=sum(x['reset'] for x in samples),
                         condition_median=median(cond),condition_max=max(cond),
                         scaled_max=max(scaled) if len(scaled)==len(samples) else None,
                         peak_abs=max(x['peak'] for x in samples),max_relative=max(x['relative'] for x in samples),
                         gpu_solves=data['gpu_solves'],five=counts['five'],corrections=counts['corrections'],
                         confirm_steps=t['F'],route_ok=route_ok,converged=t['converged'],passed=passed,**delta))
    if rows:
        write_csv(folder/'sensitivity.csv',rows)
    if gram:
        write_csv(folder/'gram.csv',gram)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--register',help='binary tag')
    p.add_argument('--work',type=Path)
    args=p.parse_args()
    if args.register:
        register(args.root,args.register)
    else:
        analyse(args.root,args.work)
