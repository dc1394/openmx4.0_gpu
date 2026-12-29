#!/usr/bin/env python3
"""Quantify grid variation without discarding or relaxing the exact NC chain test.

Use two independent runs of tests/nc_slab_probe.c and the ordinary harness.
Keep all failures. Compare each individual B-grid component before and after
the first three iterations, recomputing the production signature from the
values saved by the probe before comparing independent calculations.
"""
import argparse
from pathlib import Path
import struct

import numpy as np

from benchmark_adaptive_scf import digest, differences
from nc_check_v13 import evaluate
from report_scf_v7 import pack, unpack, write_csv
from report_scf_v13 import acceptable

CASES=('D','D-D','C6','F','M','Ffast','Mfast','F-D','M-D')


def fingerprint(values, *, normalize_zero=True):
    v=np.asarray(values,dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError('nonfinite NC grid')
    bits=(np.where(v==0.,0.,v) if normalize_zero else v).view(np.uint64)
    value=14695981039346656037
    for word in bits:
        value=((value^int(word))*1099511628211)&0xffffffffffffffff
    return f'{value:016x}'


def read_slabs(folder, nc, ranks):
    arrays={}
    for rank in range(ranks):
        path=folder/f'nc-slab.{rank}.bin'
        snapshots=[]
        with path.open('rb') as f:
            while raw:=f.read(16):
                size,signature=struct.unpack('=QQ',raw)
                if size>path.stat().st_size//8:
                    raise ValueError('incorrect NC slab length')
                values=np.frombuffer(f.read(8*size),dtype=np.float64)
                code=fingerprint(values)
                if len(values)!=size or code!=f'{signature:016x}':
                    raise ValueError('damaged NC record')
                snapshots.append((code,values))
        # Chain cases ending in -D execute two complete NC problems.
        if len(snapshots)!=(32 if folder.name in ('D-D','F-D','M-D') else 16):
            raise ValueError(f'{folder.name}: wrong number of snapshots {len(snapshots)}')
        for step in range(4):
            entry=nc['slabs'][step*ranks+rank]
            start=len(snapshots)-16+4*step
            records=snapshots[start:start+4]
            if (','.join(x[0] for x in records)!=entry['hash'] or
                    any(len(x[1])!=int(entry['elements']) for x in records)):
                raise ValueError('snapshot and SCF record disagree')
            arrays[step,rank]=np.stack([x[1] for x in records])
    return arrays


def fept(root, file_dir, memory_dir):
    """Compare F and M, including raw signed zeros and the original Intel hashes."""
    samples=[]
    for path,mode in [(file_dir,'F'),(memory_dir,'M')]:
        row=unpack(root/(path.name+'.json.gz'))
        earlier=unpack(root/f'FePt-{mode}-on.json.gz')
        if (row['mode']!=mode or not row['success'] or not row['stage_check']['completed']
                or row['ranks']!=8 or not row['cpu'] or row['inputs']!=earlier['inputs']
                or digest(path/'log')!=row['logs']['log'] or len(row['slabs'])!=32):
            raise ValueError('invalid repeat of FePt transfer')
        samples.append((row,read_slabs(path,row,8),earlier))
    (f,left,old_f),(m,right,old_m)=samples
    if any(f[k]!=m[k] for k in ('executable','libraries','materials','initial','threads')):
        raise ValueError('mismatched FePt binaries or initial conditions')
    rows=[]
    for step,rank in sorted(left):
        index=step*8+rank
        for channel,(a,b) in enumerate(zip(left[step,rank],right[step,rank],strict=True)):
            # Keep actual sign-bit differences distinct from numerical differences.
            different=(a!=b)
            opposite_zero=(a==0.) & (b==0.) & (np.signbit(a)!=np.signbit(b))
            before=[x['slabs'][index]['hash'].split(',')[channel] for x in (old_f,old_m)]
            raw=[fingerprint(v,normalize_zero=False) for v in (a,b)]
            rows.append(dict(step=step,rank=rank,channel=channel,values=len(a),
                             unequal=int(np.count_nonzero(different)),
                             opposite_zero=int(np.count_nonzero(opposite_zero)),
                             max_abs=float(np.max(np.abs(a-b))),old_file=before[0],old_memory=before[1],
                             raw_file=raw[0],raw_memory=raw[1],reproduced=raw==before,
                             file=fingerprint(a),memory=fingerprint(b)))
    write_csv(root/'FePt-signatures.csv',rows)


def archive(path):
    info=unpack(path/'results.json.gz')
    if not info['gpu'] or set(info['runs'])!=set(CASES):
        raise ValueError('incomplete GPU regression')
    grid={}
    for name,entry in info['runs'].items():
        d=path/name
        if (any(digest(d/f)!=sha for f,sha in entry['logs'].items()) or
                any(entry['exit_codes'].values()) or any((d/f).read_text()!=text
                    for f,text in entry['inputs'].items())):
            raise ValueError('changed NC job')
        full=(d/'full-log').read_text(errors='replace')
        if name in ('F','M','Ffast','Mfast','F-D','M-D'):
            if full.count('restored=1 B2D=1')!=1 or full.count('finished=1')!=2:
                raise ValueError('missing automatic restart')
            if not entry['pre']['converged']:
                raise ValueError('unconverged pre-stage')
        if name in ('F','Ffast','C6') and 'The collinear charge density is read' not in full:
            raise ValueError('no collinear checkpoints')
        if name.startswith('M') and ('source=memory' not in full or
               'The collinear charge density is read' in full or any(d.glob('ncpre*_rst/*.crst*'))):
            raise ValueError('file used for memory transfer')
        nc=evaluate(d,full,info['ranks'])
        if 'nc' in entry and nc!=entry['nc']:
            # JSON arrays stand in for coordinate tuples in the saved properties.
            import json
            if json.loads(json.dumps(nc))!=entry['nc']:
                raise ValueError('change in measured solution')
        entry['nc']=nc
        if not nc['converged'] or not nc['properties']['converged']:
            raise ValueError('missing full NC convergence')
        grid[name]=read_slabs(d,nc,info['ranks'])
        entry['records']={p.name:digest(p) for p in sorted(d.glob('nc-slab.*.bin'))}
    return info,grid


def report(root, paths):
    if len(paths)!=2 or paths[0].resolve()==paths[1].resolve():
        raise ValueError('expected two independent regression runs')
    trials=[archive(p) for p in paths]
    left,right=[d for d,g in trials]
    if any(left[key]!=right[key] for key in ('binary','chain','ranks')):
        raise ValueError('binary or MPI launch changed')
    result=[]
    maps=[]
    for repeat,(info,grid) in enumerate(trials,1):
        for name in CASES:
            entry=info['runs'][name]
            if name in ('C6','D'):
                if repeat==1:
                    continue
                ref=left['runs'][name]
                refgrid=trials[0][1][name]
                control=name+'-1'
            else:
                control='D' if name.endswith('-D') else 'C6'
                ref=info['runs'][control]
                refgrid=grid[control]
            if entry['inputs']['input.dat']!=ref['inputs']['input.dat'] and control!='C6':
                raise ValueError('mismatched direct inputs')
            a,b=entry['nc'],ref['nc']
            delta=differences(a['properties'],b['properties'])
            base=dict(repeat=repeat,case=name,control=control)
            def peak(x,y):
                return max(abs(i-j) for i,j in zip(x,y,strict=True))
            change=dict(**base,strict=entry.get('failure','passed'),steps=a['steps'],N6=a['N6'],
                        norm_delta=peak(a['norms'],b['norms']),band_delta=peak(a['band'],b['band']),
                        physics_ok=acceptable(delta,stress=False),**delta)
            if control.startswith('C6'):
                change['pre_steps']=entry['pre']['steps']
                change['pre_delta']=peak(entry['pre']['norms'],ref['pre']['norms'])
            for step in range(4):
                for channel in range(4):
                    pair=[(x[channel],refgrid[key][channel]) for key,x in grid[name].items() if key[0]==step]
                    error=max(np.max(np.abs(x-y)) for x,y in pair)
                    maps.append(dict(**base,step=step,channel=channel,max_abs=error,
                                     unequal=sum(int(np.count_nonzero(x!=y)) for x,y in pair),
                                     values=sum(len(x) for x,y in pair)))
                change['grid_'+str(step)]=max(v['max_abs'] for v in maps[-4:])
            result.append(change)
    for i,(info,_) in enumerate(trials,1):
        pack(root/f'gpu-nc-snapshots-{i}.json.gz',info)
    write_csv(root/'gpu-slab-errors.csv',maps)
    write_csv(root/'gpu-nc-chain.csv',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('directories',type=Path,nargs=2)
    p.add_argument('--fept',action='store_true',help='compare FePt F and M after archiving both probes')
    args=p.parse_args()
    if args.fept:
        fept(args.destination,*args.directories)
    else:
        report(args.destination,args.directories)
