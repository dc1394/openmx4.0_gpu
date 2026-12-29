#!/usr/bin/env python3
"""Reconstruct the NC DIISK residual from all rank-local Gram probe records."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

import numpy as np

from benchmark_adaptive_scf import digest
from harvest_scf_v10 import rank_records
from nc_check_v13 import grid_profile
from nc_roundoff_v13 import read_slabs
from nc_scf_v13 import history
from report_nc_scf_v13 import stage_evidence
from report_scf_v7 import keywords, pack, records, unpack, write_csv


def read_probe(directory):
    row=unpack(directory/'result.json.gz')
    kw=keywords(row['inputs']['input.dat'])
    if (kw['scf.spinpolarization'].lower()!='nc' or kw['scf.mixing.type'].lower()!='rmm-diisk'
            or int(kw['scf.mixing.startpulay'])!=5 or row['mode'] not in ('D','F','C6','Ref')):
        raise ValueError('expected an NC run with standard DIISK and Pulay start 5')
    if any(digest(directory/name)!=sha for name,sha in row['logs'].items()):
        raise ValueError('changed calculation output')
    full=(directory/'log').read_text(errors='replace')
    log=full.rsplit('Welcome to OpenMX',1)[-1]
    ranks=row['ranks']
    if row['mode']=='F':
        stage=stage_evidence(full,ranks,896 if row['system']=='Fe64' else 64)
        if not stage['transfer_ok'] or stage['completed']!=row['success']:
            raise ValueError('unverified NC stage in residual diagnostic')
        row['stage_check']=stage
        # The single-process driver can return nonzero after a successful
        # handoff. Retain both actual inputs even on this failure path.
        tag='ncpre_'+stage['events'][0]['generation']
        expanded=directory/(tag+'_rst')
        row['expanded']={name:(expanded/name).read_text() for name in
                         ('collinear.dat','noncollinear.dat')}
        pre,full_nc=(keywords(row['expanded'][name]) for name in ('collinear.dat','noncollinear.dat'))
        if (pre['scf.restart']!='off' or full_nc['scf.restart']!='c2n' or
                full_nc['scf.restart.filename']!=tag):
            raise ValueError('inconsistent stage inputs')
        # Reaching the NC limit after a successful transfer returns a
        # nonzero exit status. Preserve it and do not invent final properties.
        if 'scf' not in row and not stage['nc']['converged'] and row['main_code']:
            row['scf']=history(log)
            row['diagnostic_grid']=[int(x) for x in stage['events'][4]['grid'].split('x')]
    if history(log)!=row['scf']:
        raise ValueError('NC residual history changed')
    if any((directory/name).read_text()!=value for name,value in row['inputs'].items()):
        raise ValueError('modified residual input')
    row['slabs']=sorted(records(log,'<nc_slab> '),key=lambda x:(int(x['step']),int(x['owner'])))
    if ([(int(x['step']),int(x['owner'])) for x in row['slabs']]!=
            [(i,j) for i in range(4) for j in range(ranks)] or any(
                x['valid']!='1' for x in row['slabs'])):
        raise ValueError('missing B-grid data')
    read_slabs(directory,row,ranks)
    paths=[directory/f'nc-residual.{i}.csv' for i in range(ranks)]
    if set(paths)!=set(directory.glob('nc-residual.*.csv')):
        raise ValueError('incomplete rank coverage')
    samples=[]
    for path in paths:
        with path.open() as stream:
            samples.append([[int(j),int(n),int(count),float(c),float(z),float(t),float(g)]
                            for j,n,count,c,z,t,g in csv.reader(stream)])
    # DFT recomputes the final density for the forces and restart, then
    # calls Mixing_DM once more with the last SCF index. Keep this record
    # for verification, never count it as another SCF iteration.
    force='Force calculation' in log.rsplit(' steps (limit ',1)[-1]
    return dict(calculation=row,records=samples,force_update=force,hashes={p.name:digest(p) for p in
                [*paths,*directory.glob('nc-slab.*.bin')]})


def components(data):
    """Report contributions in the stored OpenMX metric, not a vector magnetization."""
    row=data['calculation']
    ranks=data['records']
    shape=row['diagnostic_grid'] if 'diagnostic_grid' in row else row['properties']['grid']
    if len(shape)!=3 or any(n<=0 for n in shape):
        raise ValueError('missing FFT grid')
    grid=math.prod(shape)
    norms=row['scf']['norms']
    extra=int(data.get('force_update',False))
    if (grid<=0 or len(ranks)!=row['ranks'] or not ranks or len(norms)<5 or
            any(len(rank)!=len(norms)-4+extra for rank in ranks)):
        raise ValueError('missing grid or Gram sample')
    for call,block in enumerate(zip(*ranks,strict=True),5):
        step=min(call,len(norms))
        iteration,active,_,_,_,_,gram=block[0]
        if (iteration!=(step if step<=6 else step-2) or active<1 or
                any((j,n,g)!=(iteration,active,gram) or count<0 or
                    any(not math.isfinite(x) or x<0 for x in (c,z,t,g))
                    for j,n,count,c,z,t,g in block) or sum(x[2] for x in block)!=grid):
            raise ValueError(f'inconsistent distributed data at step {step}')
        sums=[math.fsum(x[k] for x in block) for k in (3,4,5)]
        norm=math.sqrt(gram/(3*grid))
        if not math.isclose(math.fsum(sums),gram,rel_tol=1e-10):
            raise ValueError(f'component squares do not reproduce Gram diagonal at step {step}')
        if call>step:
            if any(s[-1][:3]!=s[-2][:3] for s in ranks):
                raise ValueError('unexpected force-stage Gram sample')
            continue
        if not math.isclose(norm,norms[step-1],rel_tol=1e-12,abs_tol=5.1e-13):
            raise ValueError(f'wrong printed residual at step {step}')
        charge,z,t=[math.sqrt(x/(3*grid)) for x in sums]
        yield dict(step=step,active=active,charge=charge,longitudinal=z,transverse=t,
                   magnetic=math.hypot(z,t),total=norm,printed=norms[step-1],
                   magnetic_fraction=(sums[1]+sums[2])/gram if gram else None)


def characterize(data):
    """Describe all Pulay steps and the last 60 without fitting a decay rate."""
    rows=list(components(data))
    for label,samples in [('all',rows),('last60',rows[-60:])]:
        fractions=[s['magnetic_fraction'] for s in samples if s['magnetic_fraction'] is not None]
        yield dict(mode=data['calculation']['mode'],window=label,start=samples[0]['step'],
                   stop=samples[-1]['step'],samples=len(samples),
                   magnetic_majority=sum(f>.5 for f in fractions),
                   median_fraction=median(fractions) if fractions else None,
                   charge_le_1em6=sum(s['charge']<=1.e-6 for s in samples),
                   magnetic_le_1em6=sum(s['magnetic']<=1.e-6 for s in samples),
                   **{'median_'+k:median(s[k] for s in samples)
                      for k in ('charge','longitudinal','transverse','magnetic','total')})


def summarize(root):
    rows=[]
    identity=None
    for mode in ('D','C6','F'):
        data=unpack(root/f'Fe64-residual-{mode}.json.gz')
        row=data['calculation']
        settings=[row[k] for k in ('executable','libraries','materials','ranks','threads')]
        if (row['mode']!=mode or row['system']!='Fe64' or not row['soc'] or row['cpu'] or
                (identity is not None and settings!=identity)):
            raise ValueError('different Fe64 NC controls')
        identity=settings
        rows.extend(characterize(data))
    write_csv(root/'Fe64-components.csv',rows)


def physical_input(text):
    """Compare the two generated decks, including the atomic records.

    The C++ pre-stage writer round-trips doubles with 17 significant
    digits. The different, generation-specific checkpoint name is checked
    separately. Keep the order of species, atom and lattice rows.
    """
    def token(word):
        try:
            x=float(word)
        except ValueError:
            return word
        if not math.isfinite(x):
            raise ValueError('nonfinite NC input')
        return x
    controls=keywords(text)
    controls.pop('scf.restart.filename',None)
    rows=[]
    for line in text.splitlines():
        words=line.partition('#')[0].split()
        if words and not words[0].lower().startswith(('scf.','level.','system.name')):
            rows.append(tuple(map(token,words)))
    return controls,rows


def checkpoint_errors(cdir,fdir,pre,tag,ranks):
    """Compare both spins before rotation, including signed-zero-only differences."""
    nx,ny,nz=pre['grid']
    for directory,prefix in ((cdir,'pre'),(fdir,tag)):
        header=directory/(prefix+'.crst_check')
        dims=list(map(int,header.read_text().split()))
        if dims!=[ranks,nx,ny,nz,1] or min(dims)<1:
            raise ValueError('inconsistent pre-stage grid')
    if len(pre['files'])!=2*ranks:
        raise ValueError('missing collinear checkpoint hashes')
    for rank in range(ranks):
        n=((nx*ny*(rank+1)+ranks-1)//ranks-(nx*ny*rank+ranks-1)//ranks)*nz
        for spin in (0,1):
            suffix=f'.crst{spin}_{rank}_0'
            source,staged=cdir/('pre'+suffix),fdir/(tag+suffix)
            sha=digest(source)
            if sha!=pre['files'].get(source.name):
                raise ValueError('modified C6 checkpoint')
            if any(p.stat().st_size!=n*8 for p in (source,staged)):
                raise ValueError('incorrect checkpoint size')
            a,b=(np.fromfile(p,dtype=np.float64) for p in (source,staged))
            if any(len(v)!=n or not np.isfinite(v).all() for v in (a,b)):
                raise ValueError('invalid checkpoint density')
            diff=a-b
            yield dict(rank=rank,spin=spin,values=n,changed=int(np.count_nonzero(a!=b)),
                       opposite_zero=int(np.count_nonzero((a==0.) & (b==0.) &
                                                         (np.signbit(a)!=np.signbit(b)))),
                       max_abs=float(np.max(np.abs(diff),initial=0.)),sum_sq=float(diff@diff),
                       C6=sha,F=digest(staged))


def stage_profiles(work,c,f):
    """Distinguish a path change from ordinary variation between GPU launches."""
    control=None
    for mode,row in [('C6',c),('F',f)]:
        folder=work/('Fe64-residual-'+mode)
        bindings=rank_records(folder,8,dict(OPENMX_EIGEN_REFINE='0',OPENMX_CUSOLVER_EMULATION='0'))
        if len(bindings)!=8 or (control is not None and bindings!=control):
            raise ValueError('inconsistent Fe64 rank bindings')
        control=bindings
        if any(digest(folder/k)!=sha for k,sha in row['logs'].items()):
            raise ValueError('modified transfer log')
        text=(folder/'log').read_text(errors='replace')
        if mode=='C6':
            before,after=(folder/'pre-log').read_text(errors='replace'),text
        else:
            before,after=text.rsplit('Welcome to OpenMX',1)
        for phase,log,steps in [('pre',before,row.get('stage_check',row)['pre']),
                                ('nc',after,row['scf'])]:
            profile=grid_profile(log)
            if (profile['gpu_solves']!=steps['steps'] or 'scf.fp32.enable=off' not in log or
                    any(s in log for s in ('scf.fp32.enable=on','FP32 full solve','GEMMul8 workspace fallback'))):
                raise ValueError('wrong NC GPU path')
            order=list(records(log,'<nc_ordered> '))
            if any(int(t['width'])!=(7 if phase=='pre' else 3) for t in order):
                raise ValueError('wrong assembly phase')
            serial=list(records(log,'<nc_serial_olp> '))
            if serial and (sorted(int(t['owner']) for t in serial)!=list(range(8)) or
                           any(int(t['pairs'])<=0 for t in serial)):
                raise ValueError('incomplete serial overlap trace')
            yield dict(mode=mode,phase=phase,steps=steps['steps'],converged=steps['converged'],
                       min_norm=min(steps['norms']),last_norm=steps['norms'][-1],
                       gpu_solves=profile['gpu_solves'],ordered=len(order),
                       serial_olp=len(serial),
                       density_records=len(profile['density']),otf_records=len(profile['otf']),
                       otf_batches=sum(int(n) for _,n in profile['otf']),
                       ordered_batches=len(profile['ordered_pairs']),
                       pair_launches=sum(int(t['pairs']) for t in profile['ordered_pairs']))


def compare_slabs(root,work):
    results=[]
    controls={}
    for mode in ('C6','F'):
        tag=f'Fe64-residual-{mode}'
        data=unpack(root/f'{tag}.json.gz')
        row=data['calculation']
        directory=work/tag
        if (row['mode']!=mode or row['system']!='Fe64' or row['ranks']!=8 or
                any(digest(directory/key)!=value for key,value in data['hashes'].items())):
            raise ValueError('different residual diagnostic')
        controls[mode]=(row,read_slabs(directory,row,8))
    (c,first),(f,second)=controls['C6'],controls['F']
    if (any(c[k]!=f[k] for k in ('executable','libraries','materials','ranks','threads'))
            or not f['stage_check']['transfer_ok'] or not c['pre']['converged']):
        raise ValueError('inconsistent C6/F transfer')
    for original,expanded in [('pre.dat','collinear.dat'),('input.dat','noncollinear.dat')]:
        if physical_input(c['inputs'][original])!=physical_input(f['expanded'][expanded]):
            raise ValueError('input geometry or solver settings changed between C6 and F')
    tag='ncpre_'+f['stage_check']['events'][0]['generation']
    if (keywords(c['inputs']['input.dat'])['scf.restart.filename']!='pre' or
            keywords(f['expanded']['noncollinear.dat'])['scf.restart.filename']!=tag):
        raise ValueError('wrong restart source')
    checkpoint=list(checkpoint_errors(work/'Fe64-residual-C6'/'pre_rst',
                                      work/'Fe64-residual-F'/(tag+'_rst'),c['pre'],tag,8))
    profiles=list(stage_profiles(work,c,f))
    if len({p['serial_olp'] for p in profiles})!=1:
        raise ValueError('different overlap controls')
    for step in range(4):
        for component in range(4):
            diffs=[np.abs(first[step,i][component]-second[step,i][component]) for i in range(8)]
            size=sum(v.size for v in diffs)
            if size!=math.prod(c['pre']['grid']):
                raise ValueError('incomplete NC slabs')
            results.append(dict(step=step,component=component,values=size,
                                max_abs=max(float(np.max(v)) for v in diffs),
                                rms=math.sqrt(math.fsum(float(v@v) for v in diffs)/size),
                                changed=sum(np.count_nonzero(v) for v in diffs)))
    write_csv(root/'Fe64-stages.csv',profiles)
    write_csv(root/'Fe64-checkpoint.csv',checkpoint)
    write_csv(root/'Fe64-transfer.csv',results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path,help='output/input diagnostic .json.gz')
    p.add_argument('--source',type=Path,help='directory from a separate NC probe launch')
    p.add_argument('--compare',type=Path,help='compare C6/F rank-local B grids from work/nc')
    p.add_argument('--summarize',action='store_true',help='analyse archived D, C6 and F together')
    args=p.parse_args()
    if args.summarize:
        summarize(args.archive)
        return
    if args.compare:
        compare_slabs(args.archive,args.compare)
        return
    data=read_probe(args.source) if args.source else unpack(args.archive)
    rows=list(components(data))
    if args.source:
        if args.archive.exists() and unpack(args.archive)!=data:
            raise ValueError('changed NC residual archive')
        pack(args.archive,data)
    write_csv(args.archive.with_name(args.archive.name.removesuffix('.json.gz')+'.csv'),rows)


if __name__=='__main__':
    main()
