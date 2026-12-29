#!/usr/bin/env python3
"""Same-process isolation and file/memory equivalence on a small magnetic cell.

This integration fixture deliberately uses cheaper settings than the Fe64 study.
It cannot provide timing evidence. Each invocation creates a fresh working tree.
"""
import argparse
import math
import os
from pathlib import Path
import re
import shlex
import subprocess

from benchmark_adaptive_scf import LIMIT, ROOT, differences, digest, parse, stop_job
from benchmark_scf_v10 import modify
from nc_scf_v13 import check_pre, deck, history
from report_scf_v7 import pack, records, stop_record


def cell(inputs, mode, offset, gpu=False, pre=False, criterion='1e-7', k=3):
    original=deck('Fe64',mode,True,not gpu,pre,inputs)
    s=modify(original,'Atoms.Number',2)
    spin='' if pre else ' 0 0 0 0 0 off'
    s=re.sub(r'(?ms)^<Atoms\.SpeciesAndCoordinates\n.*?^Atoms\.SpeciesAndCoordinates>',
             f'<Atoms.SpeciesAndCoordinates\n1 Fe {offset} 0 0 8 6{spin}\n'
             f'2 Fe 1.42 1.42 1.42 8 6{spin}\nAtoms.SpeciesAndCoordinates>',s)
    s=re.sub(r'(?ms)^<Atoms\.UnitVectors\n.*?^Atoms\.UnitVectors>',
             '<Atoms.UnitVectors\n2.84 0 0\n0 2.84 0\n0 0 2.84\nAtoms.UnitVectors>',s)
    s=modify(s,'scf.Kgrid',f'{k} {k} {k}')
    s=modify(s,'scf.maxIter',150)
    s=modify(s,'scf.energycutoff',90)
    s=modify(s,'scf.ElectronicTemperature',1200)
    if not pre:
        s=modify(s,'scf.criterion',criterion)
    if 'Atoms.Number 2\n' not in s or '2 Fe 1.42' not in s or '2.84 0 0' not in s:
        raise ValueError('invalid Fe2 test generation')
    return s


def evaluate(d, log, ranks):
    text=log.rsplit('Welcome to OpenMX',1)[-1]
    sample=history(text)
    sample['initial']=[list(map(float,xyz)) for xyz in
                       re.findall(r'<nc_initial> atom=\d+ x=(\S+) y=(\S+) z=(\S+)',text)]
    sample['density']=[list(map(float,x.split(','))) for x in
                       re.findall(r'<nc_density> step=\d+ squared=(\S+)',text)]
    if len(sample['initial'])!=2 or len(sample['density'])!=3 or not sample['converged']:
        raise ValueError('missing NC moments, densities or convergence')
    axis,=records(text,'<nc_axis> ')
    if not math.isclose(float(axis['eta']),float(axis['transverse'])/float(axis['magnitude']),
                        abs_tol=1.e-15):
        raise ValueError('inconsistent transverse spin data')
    sample['axis']=axis
    slabs=list(records(text,'<nc_slab> '))
    sample['slabs']=sorted(slabs,key=lambda s:(int(s['step']),int(s['owner'])))
    expected=[(i,r) for i in range(4) for r in range(ranks)]
    if ([(int(s['step']),int(s['owner'])) for s in sample['slabs']]!=expected or
            any(s['valid']!='1' or not re.fullmatch(r'[0-9a-f]{16}(,[0-9a-f]{16}){3}',s['hash'])
                for s in slabs)):
        raise ValueError('missing rotated density or first three B-slab signatures')
    (d/'log').write_text(text)
    sample['properties']=parse(d)
    return sample


def compare(a,b):
    if a['steps']!=b['steps']:
        raise ValueError('SCF iterations changed')
    delta=differences(a['properties'],b['properties'])
    if any(v is not None and (not math.isfinite(v) or v>LIMIT[k]) for k,v in delta.items()):
        raise ValueError(f'noncollinear solution changed {delta}')
    if a['slabs']!=b['slabs']:
        raise ValueError('grid signatures changed')
    for k in ('initial','density'):
        for x,y in zip(a[k],b[k],strict=True):
            if any(not math.isclose(i,j,abs_tol=1.e-11,rel_tol=1.e-11) for i,j in zip(x,y,strict=True)):
                raise ValueError(f'{k} changed')
    for k in ('norms','band'):
        error=max(abs(i-j) for i,j in zip(a[k],b[k],strict=True))
        if error>1.e-9:
            raise ValueError(f'mismatching SCF sequence {k}: {error}')
        delta[k]=error
    return delta


def prediction_trace(seq, splits, norms, ranks, limit, shape=None):
    """Independently replay the gate, the collective tail test and the stopping rules."""
    if not seq or 'gate' not in seq[0] or not 2<=len(norms)<=limit:
        raise ValueError('missing gate or wrong SCF budget')
    if seq[0]['gate']!='eligible':
        if len(seq)!=1 or splits:
            raise ValueError('prediction on ineligible input')
        return dict(reason=seq[0]['gate'],attempts=0,restored=False,after=0)
    steps=seq[1:-1]
    if (seq[0].get('root_dense')!='1' or seq[0].get('overlap_ok')!='1' or
            not 1<=len(steps)<=40 or 'return_after' not in seq[-1] or
            int(seq[-1]['return_after'])!=1+len(steps) or len(norms)<3+len(steps) or
            len(splits)!=len(steps)*ranks):
        raise ValueError('incomplete prediction or insufficient full NC steps')
    seconds=float(seq[-1]['prediction_s'])
    if not (math.isfinite(seconds) and seconds>=0.):
        raise ValueError('invalid prediction time')
    small=growing=completed=0
    previous=None
    for j,step in enumerate(steps,2):
        group=[r for r in splits if int(r['step'])==j]
        if int(step['step'])!=j or sorted(int(r['owner']) for r in group)!=list(range(ranks)):
            raise ValueError('incomplete spin solve group')
        valid=[r for r in group if r['valid']=='1']
        restored=step['restore']=='1'
        if len(valid)<ranks:
            reason='insufficient_states'
        else:
            if (sorted(int(r['k']) for r in group)!=list(range(ranks)) or
                    len({float(r['mu']) for r in group})!=1 or not math.isfinite(float(group[0]['mu']))):
                raise ValueError('invalid k-points or different chemical potentials')
            for r in group:
                up,down,n,keep=map(int,(r['up'],r['down'],r['n'],r['kept']))
                if (up+down!=keep or min(up,down)<2 or max(up,down)>n or
                        (shape is not None and (n,keep)!=shape)):
                    raise ValueError('incorrect retained-state counts')
            top=max(float(r['top']) for r in group)
            if (not all(0.<=float(r['top'])<=1. for r in group) or
                    top!=float(step['top'])):
                raise ValueError('invalid upper occupation or MPI reduction')
            if top>1.e-3:
                reason='occupied_tail'
            else:
                r2=float(step['R2'])
                if not (math.isfinite(r2) and r2>=0. and
                        math.isclose(math.sqrt(r2),norms[j-1],abs_tol=6.e-13,rel_tol=1.e-12)):
                    raise ValueError('unsafe or mismatched prediction norm')
                value=math.sqrt(r2)
                completed+=1
                small=small+1 if value<=1.e-4 else 0
                growing=growing+1 if previous is not None and value>2*previous else 0
                previous=value
                if growing>=2:
                    reason='residual_growth'
                elif completed>=3 and small>=2:
                    reason='return_to_nc'
                elif completed>=40 or limit-j<=2:
                    reason='iteration_limit'
                else:
                    reason='eligible'
        if (int(step['completed'])!=completed or reason!=step['reason'] or
                (reason=='eligible')!=(j<1+len(steps)) or
                restored!=(reason in ('occupied_tail','insufficient_states')) or
                (restored and float(step['R2'])!=-1.)):
            raise ValueError(f'inconsistent prediction decision at {j}')
    if seq[-1]['reason']!=reason:
        raise ValueError('inconsistent reason for return to NC')
    return dict(reason=reason,attempts=len(steps),completed=completed,restored=restored,
                after=1+len(steps),prediction_s=seconds)


def projection_result(item, reference, log, args):
    """A predicted solution never satisfies the NC stop test by itself."""
    seq=list(records(log,'<nc_prediction> '))
    item['prediction']=seq
    item['splits']=list(records(log,'<nc_projected_k> '))
    final=item['nc']
    item['projection']=prediction_trace(seq,item['splits'],final['norms'],args.ranks,
                                        stop_record(log,final)['scf_limit'],(26,52))
    if seq[0]['gate']!='eligible':
        item['error']=compare(final,reference)
        if args.gpu:
            raise ValueError('requested projection path not exercised')
        return 'unsupported, followed direct NC'
    if not args.gpu:
        raise ValueError('unexpected CPU projection')
    if args.capture:
        from check_nc_matrices_v13 import check
        item['captured']=check(args.work/'P',item['splits'])
    delta=differences(final['properties'],reference['properties'])
    item['error']=delta
    if any(v is not None and (not math.isfinite(v) or v>LIMIT[k]) for k,v in delta.items()):
        raise ValueError(f'projected final solution changed {delta}')
    return seq[-1]['reason']


def grid_profile(text):
    """Rank-local grid work and the number of GPU solves reported by the host."""
    return dict(density=re.findall(r'SETDENPROF id=(\d+) mode=([\w-]+)',text),
                ordered_pairs=list(records(text,'<nc_otf_pairs> ')),
                gpu_solves=text.count('Solving the eigenvalue problem (GPU-accelerated)'),
                otf=re.findall(r'SETHOTFDENPROF id=(\d+) batches=(\d+)',text))


def run(args):
    if args.capture and not (args.projection and args.gpu and args.ranks==args.k**3):
        raise ValueError('use --capture with --projection --gpu and one rank per full k point')
    if args.grid_controls and not args.gpu:
        raise ValueError('grid controls require the GPU solver')
    root=args.work.resolve()
    root.mkdir(parents=True,exist_ok=False)
    (root/'DFT_DATA19').symlink_to((ROOT/'DFT_DATA19').resolve(),target_is_directory=True)
    binary=args.binary.resolve(strict=True)
    chain=args.chain.resolve(strict=True)
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
         'OPENMX_EIGEN_REFINE':'0','OPENMX_CUSOLVER_EMULATION':'0'}
    if args.gpu:
        env.update(OPENMX_BAND_GPU_SWITCH_NUM='1',OPENMX_BAND_NONCOL_GPU_SWITCH_NUM='1')
    cmd=shlex.split(args.mpiexec)+['-np',str(args.ranks)]+shlex.split(args.rank_prefix)
    info=dict(binary=digest(binary),chain=digest(chain),ranks=args.ranks,gpu=args.gpu,
              purpose='functional check only',runs={})
    if args.gpu:
        info['assembly_env']={k:env[k] for k in ('SCF_TEST_V13_ORDERED','SCF_TEST_V13_OTF_PAIRS',
                              'OPENMX_SETHAM_MATRIX_GPU',
                              'OPENMX_DENSITY_GRID_GPU','OPENMX_DENSITY_GRID_GPU_LOCAL',
                              'OPENMX_BAND_PROFILE') if k in env}
    def write(name,data):
        (d/name).write_text(data)
        item['inputs'][name]=data
    def start(which,paths,log,expected_failure=False):
        with (d/log).open('w') as f:
            proc=subprocess.Popen(cmd+[str(which),*paths,'-nt','1'],cwd=d,env=env,stdout=f,
                                  stderr=subprocess.STDOUT,start_new_session=True)
            try:
                code=proc.wait(600)
            finally:
                if proc.poll() is None:
                    stop_job(proc)
        item['logs'][log]=digest(d/log)
        item.setdefault('exit_codes',{})[log]=code
        if bool(code)!=expected_failure:
            raise ValueError(f'{d.name} returned {code}')
        text=(d/log).read_text(errors='replace')
        ordered=list(records(text,'<nc_ordered> '))
        if ordered:
            item.setdefault('ordered',{})[log]=ordered
        if args.gpu and env.get('OPENMX_BAND_PROFILE')=='1':
            item.setdefault('grid_profile',{})[log]=grid_profile(text)
        if args.gpu and not expected_failure and (bool(ordered)!=(env.get('SCF_TEST_V13_ORDERED')=='1')):
            raise ValueError('ordered GPU assembly did not match the requested control')
        return text
    def input_for(name,offset,pre=False):
        return cell(args.inputs,name,offset,args.gpu,pre,args.criterion,args.k)
    cases=[('D','D'),('D-D','D'),('C6','C6'),('F','F'),('M','M'),('Ffast','Ffast'),
           ('Mfast','Mfast'),('F-D','F'),('M-D','M')]
    if args.reject:
        cases=[('limit-'+mode,mode) for mode in ('F','Mfast')]+[('bad-transfer','M')]
    if args.projection:
        cases=[('D','D'),('P','D')]
    controls={}
    if args.grid_controls:
        # Independent direct solves: no predecessor can affect a grid.
        # Keep the test's forced GPU thresholds and identical input in all four arms.
        h='OPENMX_SETHAM_MATRIX_GPU'
        dgrid='OPENMX_DENSITY_GRID_GPU'
        for key in (h,dgrid,'OPENMX_SETDENSITY_GPU','OPENMX_DENSITY_GRID_GPU_LOCAL'):
            env.pop(key,None)
        controls={'default':{},'hostH':{h:'0'},'hostD':{dgrid:'0'},'hostHD':{h:'0',dgrid:'0'}}
        cases=[(f'{key}-{i}','D') for i in (1,2,3) for key in controls]
    for key,first in cases:
        d=root/key
        d.mkdir()
        item=info['runs'][key]=dict(inputs={},logs={})
        if controls:
            env.pop(h,None)
            env.pop(dgrid,None)
            item['overrides']=controls[key.split('-')[0]]
            env.update(item['overrides'])
        try:
            if args.reject:
                source=input_for(first,'.025')
                if key=='bad-transfer':
                    source=modify(source,'scf.NCInitialization.Transfer','unknown')
                else:
                    source=modify(source,'scf.maxIter',1)
                write('input.dat',source)
                log=start(binary,['input.dat'],'full-log',expected_failure=True)
                required=('expected file or memory' if key=='bad-transfer'
                          else '<nc_stage> phase=collinear finished=0')
                if (required not in log or 'normally finished' in log or 'restored=1' in log
                        or 'phase=nc' in log or (d/'probe.out').exists()):
                    raise ValueError('failure was not contained before NC')
                item['rejected']=required
                item['stages']=list(records(log,'<nc_stage> '))
                print(key,'correctly rejected',flush=True)
                continue
            if first=='C6':
                write('pre.dat',input_for(first,'.025',True))
                start(binary,['pre.dat'],'pre-log')
                item['pre']=check_pre(d,args.ranks,2,'Fe2')
            write('input.dat',input_for(first,'.025'))
            if key=='P':
                write('input.dat',modify(input_for(first,'.025'),'scf.NCInitialization','projected'))
            if key.endswith('-D'):
                write('first.dat',modify(input_for(first,'.012'),'System.Name','previous'))
                write('input.dat',input_for('D','.025'))
                log=start(chain,['first.dat','input.dat'],'full-log')
                if log.count('<nc_followup> begin=1')!=1:
                    raise ValueError('chain did not run')
            elif key=='P' and args.capture:
                log=start(chain,['input.dat','--capture-nc'],'full-log')
            else:
                log=start(binary,['input.dat'],'full-log')
            item['stages']=list(records(log,'<nc_stage> '))
            item['memory']=list(records(log,'<nc_after_free> '))
            if key.endswith('-D') and args.gpu:
                count=2 if first=='D' else 3
                mem=item['memory']
                if ([int(r['owner']) for r in mem]!=list(range(args.ranks))*count or
                        any(r.get('valid')!='1' or not 0<int(r['free'])<=int(r['total']) for r in mem)):
                    raise ValueError('invalid device memory samples')
            if first.startswith(('F','M')):
                if log.count('restored=1 B2D=1')!=1 or log.count('finished=1')!=2:
                    raise ValueError('failed stage')
                item['pre']=history(log.split('Welcome to OpenMX')[1])
                if not item['pre']['converged']:
                    raise ValueError('unconverged pre-stage')
            if first in ('C6','F','Ffast') and 'The collinear charge density is read' not in log:
                raise ValueError('c2n not read')
            if key in ('F','Ffast'):
                files={re.sub(r'^[^.]+','pre',p.name):digest(p)
                       for p in d.glob('ncpre*_rst/*.crst[01]_*_0')}
                item['files']=files
            if first.startswith('M') and ('source=memory' not in log or 'The collinear charge density is read' in log):
                raise ValueError('file path taken instead of in-memory restart')
            if first.startswith('M') and any(d.glob('ncpre*_rst/*.crst*')):
                raise ValueError('unexpected checkpoint written by memory path')
            item['nc']=evaluate(d,log,args.ranks)
            # Archive the final NC solution even if the strict pre-stage
            # comparison fails. Such a run still fails this regression.
            if key in ('F','Ffast','M','Mfast'):
                if item['pre']['norms']!=info['runs']['C6']['pre']['norms']:
                    raise ValueError('pre-stage trajectory mismatch')
                if 'files' in item and item['files']!=info['runs']['C6']['pre']['files']:
                    raise ValueError('collinear checkpoint differs from C6')
            if controls:
                item['gpu_solves']=len(re.findall(r'<Band>\s+Solving the eigenvalue problem \(GPU-accelerated\)',log))
                if item['gpu_solves']!=item['nc']['steps']:
                    raise ValueError('unexpected CPU eigensolve')
            elif key=='P':
                item['outcome']=projection_result(item,info['runs']['D']['nc'],log,args)
                print('projected',item['outcome'],flush=True)
            elif key not in ('D','C6'):
                control='D' if key.endswith('-D') else 'C6'
                item['compared_to']=control
                item['error']=compare(item['nc'],info['runs'][control]['nc'])
            print(key,'passed',item['nc']['steps'],item['nc']['properties']['energy'],flush=True)
        except Exception as err:
            item['failure']=str(err)
            print(key,'failed',str(err),flush=True)
            if not args.keep_going:
                raise
        finally:
            pack(root/'results.json.gz',info)
    if any('failure' in r for r in info['runs'].values()):
        raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','binary','chain','work'):
        p.add_argument(k,type=Path)
    p.add_argument('--ranks',type=int,default=2)
    p.add_argument('--mpiexec',default='mpiexec')
    p.add_argument('--rank-prefix',default='')
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--capture',action='store_true',help='compare real H, S, eigenvalues and backtransformed C')
    p.add_argument('--k',type=int,default=3)
    p.add_argument('--criterion',default='1e-7')
    p.add_argument('--keep-going',action='store_true')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--reject',action='store_true',help='exercise stage failure paths separately')
    group.add_argument('--projection',action='store_true',help='test direct vs. projected NC separately')
    group.add_argument('--grid-controls',action='store_true',help='isolate CUDA grid variation in repeated direct solves')
    run(p.parse_args())
