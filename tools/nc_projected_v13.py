#!/usr/bin/env python3
"""Audit a projected NC trajectory and run a separate Fe64 diagnostic (v13 pp. 28–30).

This is never a timing pair. Matrix capture is confined to the test driver.
The total step budget includes predictions, but N6 can only come from full NC.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

from benchmark_adaptive_scf import ROOT, bundled_libraries, differences, digest, parse, stop_job
from benchmark_scf_v3 import material_hashes
from benchmark_scf_v10 import metrics, modify
from harvest_scf_v10 import rank_records
from nc_check_v13 import prediction_trace
from nc_fe64_v13 import ENV, trace_ok
from nc_scf_v13 import deck, history
from report_scf_v7 import pack, records, stop_record, unpack, write_csv


def fe64(inputs):
    return modify(deck('Fe64','D',True,False,inputs=inputs),'scf.NCInitialization','projected')


def launch(args):
    d=args.directory.resolve()
    binary=args.launch.resolve(strict=True)
    data=fe64(args.inputs)
    if ('CUDA_MPS_PIPE_DIRECTORY' not in os.environ or
            (d.parent/'DFT_DATA19').resolve()!=(ROOT/'DFT_DATA19').resolve()):
        raise ValueError('need a dedicated MPS session and the correct material path')
    if args.keep==1664 and not args.capture:
        raise ValueError('full retention is a matrix-capture diagnostic only')
    d.mkdir()
    (d/'input.dat').write_text(data)
    env={**os.environ,**ENV,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    for key in ('OPENMX_EIGEN_REFINE_PRODUCTS','OPENMX_BAND_GPU_MAX_CONCURRENT_K','SCF_TEST_V13_NC_FULL'):
        env.pop(key,None)
    if args.keep==1664:
        env['SCF_TEST_V13_NC_FULL']='1'
    command=shlex.split(args.mpiexec)+['-np','8']+shlex.split(args.rank_prefix)+[str(binary),'input.dat']
    if args.capture:
        command.append('--capture-nc')
    command+=['-nt','2']
    row=dict(tag=d.name,mode='P',capture=args.capture,keep=args.keep,system='Fe64',soc=True,cpu=False,ranks=8,
             controls={k:env[k] for k in ('SCF_TEST_V13_ORDERED','SCF_TEST_V13_NC_FULL',
                       'OPENMX_DENSITY_GRID_GPU','OPENMX_DENSITY_GRID_GPU_LOCAL',
                       'SCF_TEST_V13_SERIAL_OLP') if k in env},
             threads=2,executable=digest(binary),libraries=bundled_libraries(binary),
             materials=material_hashes(data),inputs={'input.dat':data},started=time.time(),
             purpose='NC projection diagnostic only')
    with (d/'log').open('w') as f:
        t0=time.monotonic()
        proc=subprocess.Popen(command,cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            row['code']=proc.wait(args.timeout)
        finally:
            if proc.poll() is None:
                stop_job(proc)
            row.update(wall_s=time.monotonic()-t0,ended=time.time(),
                       logs={p.name:digest(p) for p in (d/'log',d/'probe.out') if p.exists()})
            (d/'metadata.json').write_text(json.dumps(row,indent=2)+'\n')
    if row['code']:
        raise ValueError(f'{d.name} returned {row["code"]}')


def analyse(args):
    d=args.directory
    row=json.loads((d/'metadata.json').read_text())
    if (row['inputs']!={'input.dat':fe64(args.inputs)} or
            (d/'input.dat').read_text()!=row['inputs']['input.dat'] or
            row['logs']!={k:digest(d/k) for k in ('log','probe.out')} or row['code']!=0):
        raise ValueError('missing or changed trial')
    log=(d/'log').read_text(errors='replace')
    nc=history(log)
    stop=stop_record(log,nc)
    row.update(scf=nc,stop=stop,properties=parse(d),bindings=rank_records(d,8,ENV),
               initial=[list(map(float,xyz)) for xyz in
                        re.findall(r'<nc_initial> atom=\d+ x=(\S+) y=(\S+) z=(\S+)',log)],
               densities=[list(map(float,s.split(','))) for s in
                          re.findall(r'<nc_density> step=\d+ squared=(\S+)',log)],
               slabs=list(records(log,'<nc_slab> ')),prediction=list(records(log,'<nc_prediction> ')),
               splits=list(records(log,'<nc_projected_k> ')))
    axis,=records(log,'<nc_axis> ')
    if (not trace_ok(row) or len(row['bindings'])!=8 or stop['scf_limit']!=360 or
            stop['criterion']!=1.e-10 or any(x in log for x in
                ('scf.fp32.enable=on','FP32 full solve','GEMMul8 workspace fallback')) or
            log.count('Solving the eigenvalue problem (GPU-accelerated)')!=nc['steps'] or
            not math.isclose(float(axis['eta']),float(axis['transverse'])/float(axis['magnitude']),
                             abs_tol=1.e-15) or abs(row['properties']['electrons']-896)>1.e-5):
        raise ValueError('bad NC input, trace or solver path')
    row['axis']=axis
    serial=list(records(log,'<nc_serial_olp> '))
    if row['controls'].get('SCF_TEST_V13_SERIAL_OLP')=='1':
        if (not row['capture'] or sorted(int(v['owner']) for v in serial)!=list(range(8))
                or any(int(v['pairs'])<=0 for v in serial)):
            raise ValueError('missing serialized overlap control')
        row['serial_olp']=sorted(serial,key=lambda v:int(v['owner']))
    elif serial:
        raise ValueError('unexpected serialized overlap control')
    ns=prediction_trace(row['prediction'],row['splits'],nc['norms'],8,360,(832,row['keep']))
    retention=list(records(log,'<nc_retention> '))
    row['retention']=retention
    if ((retention or row['keep']==1664) and
            [(int(t['step']),int(t['kept']),int(t['available'])) for t in retention]!=
            [(i,row['keep'],1664) for i in range(2,ns['attempts']+2)]):
        raise ValueError('incorrect projected state budget')
    if ns['attempts'] and (axis['spin_gate']!='eligible' or int(axis['reversed']) or
                           float(axis['z'])<=1.e-3 or not float(axis['eta'])<=.05):
        raise ValueError('incorrect magnetic gate')
    row['projection']=ns
    after=ns['after']
    post=nc['norms'][after:]
    # The raw history includes predicted solves. Only full-NC thresholds count.
    for key in ('N5','N6','N8','r','points'):
        nc.pop(key)
    row['full_nc']=dict(steps=len(post),best=min(post),**metrics(post,5))
    n6=row['full_nc']['N6']
    row['full_nc']['N6_total']=None if n6 is None else after+n6
    if row['capture'] and row['splits'] and all(r['valid']=='1' for r in row['splits'] if int(r['step'])==2):
        from check_nc_matrices_v13 import check
        row['captured']=check(d,row['splits'],electrons=896,temperature=600)
    pack(args.output,row)
    print(d.name,ns,row['full_nc'],nc['converged'])


def operator_error(left,right,n):
    """Compare physical complex entries of two n x n matrices, including phase."""
    import numpy as np
    if n<=0 or any(p.stat().st_size!=n*n*16 for p in (left,right)):
        raise ValueError('wrong operator shape')
    a,b=(np.fromfile(path,dtype=np.complex128) for path in (left,right))
    if any(len(x)!=n*n or not np.isfinite(x).all() for x in (a,b)):
        raise ValueError('corrupt operator')
    d=np.abs(a-b)
    norm=float(np.linalg.norm(a))
    return dict(entries=n*n,changed=int(np.count_nonzero(d)),max_abs=float(d.max()),
                relative=float(np.linalg.norm(d))/norm if norm else None)


def compare(root,work=None):
    """Keep fixed-operator truncation errors separate from complete SCF differences."""
    a,b=[unpack(root/f'Fe64-P{n}.json.gz') for n in (1075,1664)]
    if (any(a[k]!=b[k] for k in ('inputs','executable','libraries','materials','bindings')) or
            a.get('serial_olp')!=b.get('serial_olp') or
            b['controls']!={**a['controls'],'SCF_TEST_V13_NC_FULL':'1'} or
            'SCF_TEST_V13_NC_FULL' in a['controls'] or (a['keep'],b['keep'])!=(1075,1664)):
        raise ValueError('inconsistent controls in cutoff comparison')
    if not all('captured' in row for row in (a,b)):
        return dict(checked=False,reason='no complete projected solve')
    def operators(row):
        return {name:sha for k in row['captured']['kpoints'] for name,sha in k['files'].items()
                if name.rsplit('-',1)[-1] in ('h11.bin','h22.bin','h12.bin','s.bin')}
    first,second=operators(a),operators(b)
    if len(first)!=32 or set(first)!=set(second):
        raise ValueError('incomplete operator sets')
    changed=sorted(name for name in first if first[name]!=second[name])
    if work:
        from check_nc_matrices_v13 import compare_occupied
        rows=[]
        for name in sorted(first):
            left=work/'Fe64-P1075'/name
            right=work/'Fe64-P1664'/name
            if digest(left)!=first[name] or digest(right)!=second[name]:
                raise ValueError('capture changed after solve')
            rows.append(dict(file=name,identical=name not in changed,**operator_error(left,right,832)))
        measured=list(compare_occupied(work/'Fe64-P1075',work/'Fe64-P1664',
                                       a['captured'],b['captured']))
        if [s['k'] for s in measured]!=list(range(8)):
            raise ValueError('incomplete captured density comparison')
        write_csv(root/'Fe64-matrices.csv',rows)
        write_csv(root/'Fe64-captured-density.csv',measured)
    projected=a['captured']
    trial=b['captured']
    converged=all(row['scf']['converged'] and row['full_nc']['N6'] is not None for row in (a,b))
    return dict(checked=True,changed_operators=changed,both_converged_with_N6=converged,
                same_first_operator=not changed,
                identical_printed_trajectory={k:a['scf'][k]==b['scf'][k] for k in ('norms','band')},
                fixed_operator_mu=projected['delta_mu_full'],
                fixed_operator_band=projected['delta_band_full'],
                fixed_operator_max_density=max(m['density_full'] for m in projected['kpoints']),
                fixed_operator_max_edm=max(m['energy_density_full'] for m in projected['kpoints']),
                measured_mu=trial['common_mu']-projected['common_mu'],
                measured_band=b['scf']['band'][1]-a['scf']['band'][1],
                last_iteration_differences=differences(a['properties'],b['properties']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--work',type=Path,help='compare archived hashes with raw Fe64 capture directories')
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--launch',type=Path)
    action.add_argument('--output',type=Path)
    action.add_argument('--compare',action='store_true')
    parser.add_argument('--mpiexec',default='mpiexec --bind-to none')
    parser.add_argument('--rank-prefix',default='')
    parser.add_argument('--timeout',type=float,default=9000)
    parser.add_argument('--keep',type=int,choices=(1075,1664),default=1075)
    parser.add_argument('--capture',action='store_true')
    args=parser.parse_args()
    if args.compare:
        print(json.dumps(compare(args.directory,args.work),allow_nan=False,indent=2))
    elif args.inputs is None:
        parser.error('--inputs is required for individual trials')
    elif args.launch:
        launch(args)
    else:
        analyse(args)
