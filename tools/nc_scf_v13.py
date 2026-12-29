#!/usr/bin/env python3
"""One independently auditable NC initialization trial (v13, pp. 22–27, 31)."""
import argparse
import array
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

from benchmark_adaptive_scf import ROOT, bundled_libraries, digest, parse, last, stop_job
from benchmark_scf_v10 import metrics
from benchmark_scf_v3 import material_hashes
from report_scf_v7 import pack

MODES = ('D', 'Ref', 'C4', 'C6', 'C8', 'C10', 'K2S', 'F', 'Ffast', 'M', 'Mfast', 'F9')


def geometry(path, nc):
    rows = [line.split('#')[0].split() for line in path.read_text().splitlines()]
    rows = [row for row in rows if row]
    keys = [row[0].lower() for row in rows]
    data = []
    for label in ['species.number', 'definition.of.atomic.species', 'atoms.unitvectors.unit',
                  'atoms.unitvectors', 'atoms.number', 'atoms.speciesandcoordinates.unit',
                  'atoms.speciesandcoordinates']:
        if label in keys:
            data.append(rows[keys.index(label)])
        else:
            source = rows[keys.index('<'+label):keys.index(label+'>')+1]
            if label == 'atoms.speciesandcoordinates':
                for i, atom in enumerate(source[1:-1], 1):
                    if int(atom[0]) != i or len(atom)<7:
                        raise ValueError('bad atom table')
                    source[i] = atom[:7]+(['0', '0', '0', '0', '0', 'off'] if nc else [])
            data.extend(source)
    return '\n'.join(' '.join(row) for row in data)


def deck(system, mode, soc, cpu, pre=False, inputs=None):
    if system=='FePt':
        data=geometry(ROOT/'work/FePt-NC-SCF.dat',not pre)
        if data!=geometry(ROOT/'work/FePt.dat',not pre):
            raise ValueError('official FePt inputs disagree')
        temperature, cutoff, grid, maximum=300,200,17,200
    elif system=='Fe64':
        data=geometry(inputs/'Fe64k2max360.dat',not pre)
        temperature, cutoff, grid, maximum=600,110,2,360
    else:
        raise ValueError(system)
    settings = {
        'System.Name': 'pre' if pre else 'probe',
        'level.of.stdout': 1, 'level.of.fileout': 2, 'scf.XcType': 'GGA-PBE',
        'scf.SpinPolarization': 'on' if pre else 'nc',
        'scf.SpinOrbit.Coupling': 'on' if soc and not pre else 'off',
        'scf.ElectronicTemperature': temperature, 'scf.energycutoff': cutoff,
        'scf.maxIter': maximum, 'scf.EigenvalueSolver': 'Band',
        'scf.Kgrid': f'{grid} {grid} {grid}', 'scf.Mixing.Type': 'rmm-diisk',
        'scf.Init.Mixing.Weight': '0.10', 'scf.Min.Mixing.Weight': '0.001', 'scf.Max.Mixing.Weight': '0.40',
        'scf.Mixing.History': 12, 'scf.Mixing.StartPulay': 5, 'scf.Mixing.EveryPulay': 1 if pre else 2,
        'scf.criterion': '1e-12' if mode=='Ref' else '1e-10',
        'scf.Constraint.NC.Spin': 'off', 'scf.stress.tensor': 'off', 'MD.Type': 'Nomd', 'MD.maxIter': 1,
        'scf.fp32.enable': 'off', 'scf.gemmul8.enable': 'off',
        'scf.eigen.lib': 'elpa2' if cpu else 'gpusolver', 'scf.Adaptive': 'off',
        'scf.NCInitialization.Trace': 'on', 'scf.restart': 'alloff'}
    if pre:
        settings.update({'scf.restart':'off', 'scf.Adaptive':'mixing', 'scf.Adaptive.ChargeScreening':'on',
                         'scf.criterion':'1e-'+(mode[1:] if mode.startswith('C') else '6')})
        if mode=='K2S':
            settings['scf.Adaptive.SpinMix']='extended'
        else:
            settings['scf.Adaptive.Width']='none'
    elif mode.startswith('C') or mode=='K2S':
        settings.update({'scf.restart':'c2n','scf.restart.filename':'pre',
                         'scf.Restart.Spin.Angle.Theta':0,'scf.Restart.Spin.Angle.Phi':0})
    elif mode.startswith(('F','M')):
        settings['scf.NCInitialization']='staged'
        if mode.startswith('M'):
            settings['scf.NCInitialization.Transfer']='memory'
        if mode.endswith('fast'):
            settings['scf.NCInitialization.DensityOnly']='on'
        if mode=='F9':
            if system!='FePt':
                raise ValueError('9^3 pre-grid only used for FePt')
            settings['scf.NCInitialization.PreKgrid']='9 9 9'
    return data+'\n'+'\n'.join(f'{key} {value}' for key,value in settings.items())+'\n'


def history(log):
    values = [float(x) for x in re.findall(r'<DFT>\s+NormRD\s*=\s*(\S+)',log)]
    energy = re.findall(r'<DFT>\s+Uele\s*=\s*(\S+)\s+dUele\s*=\s*(\S+)',log)
    status, steps = last(r'SCF (converged|unconverged) after (\d+) steps', log)
    if len(values)!=int(steps) or len(energy)!=len(values):
        raise ValueError('incomplete residual/energy history')
    return dict(steps=int(steps),converged=status=='converged',norms=values,
                band=[float(a) for a,b in energy],delta=[float(b) for a,b in energy],
                **metrics(values,5))


def check_pre(directory, ranks, atoms, system):
    log=(directory/'pre-log').read_text(errors='replace')
    result=history(log)
    if not result['converged'] or 'normally finished' not in log:
        raise ValueError('unconverged pre-stage')
    moment=float(last(r'Total Spin Moment \(muB\)\s*=\s*(\S+)',log))
    count=float(last(r'total=\s*(\S+)\s+ideal\(neutral\)',(directory/'pre.out').read_text()))
    if not moment>0 or not abs(count-(64 if system=='FePt' else 14*atoms))<=1e-5:
        raise ValueError('wrong pre-stage charge or magnetic state')
    folder=directory/'pre_rst'
    nr,nx,ny,nz,spin=map(int,(folder/'pre.crst_check').read_text().split())
    if (nr,spin)!=(ranks,1) or min(nx,ny,nz)<1:
        raise ValueError('incompatible checkpoint')
    files={}
    for rank in range(ranks):
        n=((nx*ny*(rank+1)+nr-1)//nr-(nx*ny*rank+nr-1)//nr)*nz
        for channel in (0,1):
            path=folder/f'pre.crst{channel}_{rank}_0'
            buf=array.array('d')
            buf.frombytes(path.read_bytes())
            if len(buf)!=n or not all(map(math.isfinite,buf)):
                raise ValueError(f'bad density: {path.name}')
            files[path.name]=digest(path)
    result.update(electrons=count,moment=moment,grid=[nx,ny,nz],files=files)
    return result


def run(args):
    target=args.output.resolve()
    target.mkdir(parents=True,exist_ok=True)
    d=target/args.tag
    d.mkdir()
    materials=(ROOT/'DFT_DATA19').resolve()
    if not (target/'DFT_DATA19').exists():
        (target/'DFT_DATA19').symlink_to(materials,target_is_directory=True)
    if (target/'DFT_DATA19').resolve()!=materials:
        raise ValueError('unexpected material path')
    binary=args.executable.resolve(strict=True)
    modes=args.mode
    separate=modes.startswith('C') or modes=='K2S'
    common=(args.system,modes,args.soc,args.cpu)
    data=deck(*common,inputs=args.inputs)
    (d/'input.dat').write_text(data)
    if separate:
        (d/'pre.dat').write_text(deck(*common,pre=True,inputs=args.inputs))
    env=os.environ.copy()
    env.update(OPENMX_CUSOLVER_EMULATION='0', OPENMX_EIGEN_REFINE='0', OMP_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if not args.cpu and 'CUDA_MPS_PIPE_DIRECTORY' not in env:
        raise ValueError('expected a dedicated MPS session')
    command=shlex.split(args.mpiexec)+['-np',str(args.ranks)]+shlex.split(args.rank_prefix)+[str(binary)]
    row=dict(tag=args.tag,mode=modes,system=args.system,soc=args.soc,cpu=args.cpu,
             ranks=args.ranks,threads=args.threads,executable=digest(binary),libraries=bundled_libraries(binary),
             materials=material_hashes(data),inputs={p.name:p.read_text() for p in d.glob('*.dat')},
             seed=args.seed,started=time.time(),success=False)
    (d/'metadata.json').write_text(json.dumps(row,indent=2)+'\n')
    def launch(pre):
        name='pre.dat' if pre else 'input.dat'
        key='pre' if pre else 'main'
        with (d/('pre-log' if pre else 'log')).open('w') as f:
            t0=time.monotonic()
            proc=subprocess.Popen(command+[name,'-nt',str(args.threads)],cwd=d,env=env,
                                  stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                code=proc.wait(args.timeout)
            finally:
                if proc.poll() is None:
                    stop_job(proc)
            end=time.monotonic()
        row[key+'_s']=end-t0
        row[key+'_code']=code
        if code:
            raise ValueError(f'{key} return code {code}')
        return t0,end
    try:
        if separate:
            start,mid=launch(True)
            row['pre']=check_pre(d,args.ranks,4 if args.system=='FePt' else 64,args.system)
        t0,finish=launch(False)
        row['transfer_s']=t0-mid if separate else 0
        row['wall_s']=finish-(start if separate else t0)
        if abs(row['wall_s']-row.get('pre_s',0)-row['transfer_s']-row['main_s'])>1e-6:
            raise ValueError('timing boundaries')
        log=(d/'log').read_text(errors='replace')
        if modes.startswith(('F','M')):
            if log.count('restored=1 B2D=1')!=1 or log.count('finished=1')!=2:
                raise ValueError('staged calculation did not switch')
            row['stages']=re.findall(r'^<nc_stage> (.*)$',log,re.M)
            row['expanded']={p.name:p.read_text() for p in d.glob('ncpre*_rst/*.dat')}
            pre,log=log.rsplit('Welcome to OpenMX',1)
            row['pre']=history(pre)
        if (separate or modes.startswith('F')) and not (
                'The collinear charge density is read' in log and 'Found restart files' in log):
            raise ValueError('no evidence of c2n transfer')
        if 'Could not find restart' in log or 'scf.fp32.enable=on' in log or 'FP32 full solve' in log:
            raise ValueError('precision or restart mismatch')
        row['scf']=history(log)
        row['properties']=parse(d)
        row['initial']=[list(map(float,xyz)) for xyz in re.findall(r'<nc_initial> atom=\d+ x=(\S+) y=(\S+) z=(\S+)',log)]
        row['densities']=[list(map(float,s.split(','))) for s in re.findall(r'<nc_density> step=\d+ squared=(\S+)',log)]
        if (len(row['initial'])!=len(row['properties']['atoms']) or len(row['densities'])!=3 or
            len({tuple(values) for values in row['densities']})!=3):
            raise ValueError('missing initial spins or repeated densities')
        if separate and tuple(row['pre']['grid'])!=tuple(row['properties']['grid']):
            raise ValueError('changed grid')
        row['success']=row['scf']['converged']
        if not row['success']:
            row['reason']='unconverged NC'
    except (ValueError,IndexError,OSError,subprocess.TimeoutExpired) as exc:
        row['reason']=str(exc)
    row['logs']={p.name:digest(p) for p in d.iterdir() if p.name in ('pre-log','log','pre.out','probe.out')}
    row['ended']=time.time()
    (d/'result.json').write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    pack(d/'result.json.gz',row)
    print(args.tag,row.get('reason','OK'),row.get('wall_s'),row.get('scf',{}).get('steps'),flush=True)
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('system',choices=['FePt','Fe64'])
    p.add_argument('mode',choices=MODES)
    p.add_argument('tag')
    p.add_argument('executable',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--inputs',type=Path)
    p.add_argument('--soc',action='store_true')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--ranks',type=int,default=8)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mpiexec',default='mpiexec')
    p.add_argument('--rank-prefix',default='')
    p.add_argument('--timeout',type=float,default=5400)
    result=run(p.parse_args())
    raise SystemExit(0 if result['success'] else 1)
