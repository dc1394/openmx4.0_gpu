#!/usr/bin/env python3
"""Freeze and analyse Fe64 NC+SOC runs. The FePt and Fe2 checks have no timing weight."""
import argparse
import csv
import math
from pathlib import Path
import random
import re

from benchmark_adaptive_scf import differences, digest
from benchmark_scf_v3 import material_hashes
from design_scf_v10 import load
from harvest_scf_v10 import rank_records
from nc_scf_v13 import deck
from plan_scf_v10 import freeze
from report_scf_v7 import pack, records, stop_record, unpack, write_csv
from report_scf_v10 import dump, manifest, timing
from report_scf_v13 import acceptable
from report_nc_scf_v13 import stage_evidence
from study_scf_v13 import plan_pairs

PHASES=('reference','explore','pilot','confirm','pilotF','confirmF')
ENV={'OPENMX_EIGEN_REFINE':'0','OPENMX_CUSOLVER_EMULATION':'0'}


def design(phase, size=None):
    """Here the seed controls order only. OpenMX's actual initial vectors are archived."""
    seed=1360000+PHASES.index(phase)*1000
    rng=random.Random(seed)
    if phase=='reference':
        rounds=[['Ref']]
    elif phase=='explore':
        modes=['D','C6','C4','C8','C10','K2S']
        rounds=[rng.sample(modes,len(modes)) for i in range(2)]
    else:
        n=4 if phase.startswith('pilot') else size
        if not n or (n!=4 and not 6<=n<=24) or n%2 or (phase.startswith('confirm') and n<6):
            raise ValueError('expected 4 pilot pairs or an even number of 6..24 new pairs')
        two=['D','F' if phase.endswith('F') else 'C6']
        rounds=[two[::order] for order in [1,-1]*(n//2)]
        rng.shuffle(rounds)
    for pair,labels in enumerate(rounds,1):
        for index,mode in enumerate(labels):
            yield dict(tag=f'Fe64-{phase}-{pair:02}-{mode}',phase=phase,pair=pair,index=index,
                       seed=seed,mode=mode,warm=phase=='explore' and pair==1)


def fept_ready(folder):
    path=folder/'fept-functional.csv'
    if not path.is_file():
        return False
    with path.open() as stream:
        ok={(r['tag'],r['mode'],r['soc']) for r in csv.DictReader(stream)
            if r['functional_ok']=='True' and r['read_required']==r['read_verified']}
    # A separate same-binary control for F must never substitute for one
    # of the four original D/C6 checks.
    return all((f'FePt-{mode}-{soc}',mode,flag) in ok for mode in ('D','C6')
               for soc,flag in [('on','True'),('off','False')])


def register(root, phase, binary):
    out=root/'nc'
    size=None
    if not fept_ready(out):
        raise ValueError('FePt density-update and c2n checks required first')
    if phase=='explore' and not (out/'Fe64-reference-01-Ref.json.gz').exists():
        raise ValueError('measure the independent NC reference first')
    if phase.startswith('pilot') and not load(out/'Fe64-explore.json')['eligible']:
        raise ValueError('D and C6 do not both qualify in the exploration')
    if phase=='pilotF':
        fept=out/'FePt-F-on.json.gz'
        if not fept.exists() or not unpack(fept).get('stage_check',{}).get('completed'):
            raise ValueError('check the FePt automatic switch first')
        if not (out/f'gpu-{binary}-fe2.csv').is_file():
            raise ValueError('check the same-process GPU chain first')
    if phase.startswith('confirm'):
        pilot=load(out/('Fe64-'+phase.replace('confirm','pilot')+'.json'))
        if pilot['hold']:
            raise ValueError('pilot did not qualify')
        size=pilot['planned']
    sha=manifest(root/'launch'/('binaries-'+binary+'.sha256'))
    trials=list(design(phase,size))
    for t in trials:
        mode=t['mode']
        t['inputs']={'input.dat':deck('Fe64',mode,True,False,inputs=root/'inputs')}
        if mode.startswith('C') or mode=='K2S':
            t['inputs']['pre.dat']=deck('Fe64',mode,True,False,True,root/'inputs')
    source=root/'inputs/Fe64k2max360.dat'
    freeze(root/'launch'/('Fe64-'+phase+'.json'),
           dict(binary=binary,files=sha,trials=trials,source=digest(source),
                materials=material_hashes(source.read_text()),runner=digest(Path(__file__).with_name('nc_scf_v13.py'))))
    for t in trials:
        print(t['tag'],t['mode'],t['seed'])


def audit(directory, trial):
    """Keep the original failure intact, including SCF limits and failed transfers."""
    row=unpack(directory/'result.json.gz')
    if (any(row[k]!=trial[k] for k in ('tag','mode','seed','inputs')) or
            row['system']!='Fe64' or row['cpu'] or not row['soc'] or
            (row['ranks'],row['threads'])!=(8,2)):
        raise ValueError('unexpected NC job')
    if any((directory/k).read_text()!=v for k,v in row['inputs'].items()):
        raise ValueError('different NC input')
    if any(digest(directory/k)!=v for k,v in row['logs'].items()):
        raise ValueError('different NC output')
    if row['mode']=='F' and 'log' in row['logs']:
        row['stage_check']=stage_evidence((directory/'log').read_text(errors='replace'),8,896)
    if 'scf' not in row:
        return row
    full=(directory/'log').read_text(errors='replace')
    log=full.rsplit('Welcome to OpenMX',1)[-1]
    row['bindings']=rank_records(directory,8,ENV)
    row['stop']=stop_record(log,row['scf'])
    row['axis']=list(records(log,'<nc_axis> '))
    row['slabs']=list(records(log,'<nc_slab> '))
    row['restored']=('The collinear charge density is read' in log and 'Found restart files' in log
                     and 'Could not find restart' not in log)
    before=((directory/'pre-log').read_text(errors='replace') if 'pre-log' in row['logs']
            else full.rsplit('Welcome to OpenMX',1)[0] if 'pre' in row else '')
    def solves(text):
        return len(re.findall(r'<Band>\s+Solving the eigenvalue problem \(GPU-accelerated\)',text))
    row['gpu_nc']=solves(log)
    row['gpu_pre']=solves(before)
    row['precision_ok']=all(token not in (before+log) for token in
                            ('scf.fp32.enable=on','FP32 full solve','GEMMul8 workspace fallback'))
    if 'pre' in row:
        row['pre_stop']=stop_record(before,row['pre'])
        row['pre_moments']=[float(x) for x in re.findall(r'Total Spin Moment \(muB\)\s*=\s*(\S+)',before)]
        row['pre']['moment']=row['pre_moments'][-1] if row['pre_moments'] else None
    return row


def trace_ok(row):
    """Check the complete, rank-resolved initial grid and first three updates."""
    initial=row.get('initial',[])
    if len(initial)!=64 or any(len(v)!=3 or not all(map(math.isfinite,v)) or v[2]<=0 for v in initial):
        return False
    densities=row.get('densities',[])
    if len(densities)!=3 or any(len(v)!=4 or not all(map(math.isfinite,v)) for v in densities):
        return False
    grid=math.prod(row['properties']['grid'])
    seen=set()
    counts=[0]*4
    for slab in row.get('slabs',[]):
        step,rank,n=map(int,(slab['step'],slab['owner'],slab['elements']))
        if (not 0<=step<4 or not 0<=rank<8 or (step,rank) in seen or n<=0 or slab['valid']!='1'
                or not re.fullmatch(r'[0-9a-f]{16}(,[0-9a-f]{16}){3}',slab['hash'])):
            return False
        seen.add((step,rank))
        counts[step]+=n
    return len(seen)==32 and counts==[grid]*4


def check(row, ref=None):
    mode=row['mode']
    nc=row.get('scf',{})
    pre=row.get('pre',{})
    props=row.get('properties',{})
    separate=mode.startswith('C') or mode=='K2S'
    staged=separate or mode=='F'
    item=dict(tag=row['tag'],mode=mode,pre=pre.get('steps'),pre_norm=pre.get('final_norm'),
              pre_z=pre.get('moment'),steps=nc.get('steps'),N6=nc.get('N6'),
              first=nc['norms'][0] if nc else None,final=nc.get('final_norm'),
              gpu_pre=row.get('gpu_pre'),gpu_nc=row.get('gpu_nc'),restored=row.get('restored'),
              pre_s=row.get('pre_s'),transfer_s=row.get('transfer_s'),main_s=row.get('main_s'),
              wall_s=row.get('wall_s'),converged=nc.get('converged'),
              trace_ok=trace_ok(row) if props else False,accepted=False)
    if not nc:
        return dict(item,reason=row.get('reason','execution failure'))
    # Mixing_DM overwrites the first printed NormRD with 1.0. Keep that
    # value in the archive, and also show the next, informative sample.
    norms=nc['norms']
    prev=pre.get('norms',[])
    item.update(second=norms[1] if len(norms)>1 else None,
                minimum=min(norms),minimum_step=norms.index(min(norms))+1,
                pre_previous=prev[-2] if len(prev)>1 else None,
                pre_delta=pre['delta'][-1] if pre.get('delta') else None,
                nc_delta=nc['delta'][-1] if nc.get('delta') else None)
    item.update(energy=props['energy'],electrons=props['electrons'],
                **dict(zip(('spin_x','spin_y','spin_z'),props['total_spin'],strict=True)))
    if not row['success'] or not nc['converged'] or not props['converged']:
        return dict(item,reason=row.get('reason','unconverged NC'))
    if staged and (not pre.get('converged') or not (pre.get('moment') or 0)>0):
        return dict(item,reason='wrong pre-stage')
    if row['restored']!=staged:
        return dict(item,reason='wrong restart')
    if mode=='F' and not row.get('stage_check',{}).get('completed'):
        return dict(item,reason='unverified same-process transfer')
    if not item['trace_ok']:
        return dict(item,reason='incomplete grid or initial spin record')
    if not math.isclose(row['wall_s'],row.get('pre_s',0)+row['transfer_s']+row['main_s'],abs_tol=1.e-6):
        return dict(item,reason='timing mismatch')
    if (not row['precision_ok'] or len(row['bindings'])!=8 or row['gpu_nc']!=nc['steps']
            or row['gpu_pre']!=pre.get('steps',0)):
        return dict(item,reason='wrong execution path')
    if not nc['N6']:
        return dict(item,reason='N6 not reached')
    spins=props['spins']
    if (len(spins)!=64 or not all(v[2]>0 for v in spins) or not props['total_spin'][2]>0 or
            not abs(props['electrons']-896)<=1.e-5):
        return dict(item,reason='wrong magnetic state or charge')
    if mode=='Ref':
        ref=props
    if not ref:
        return dict(item,reason='no qualified NC reference')
    delta=differences(props,ref)
    item.update({'delta_'+k:v for k,v in delta.items()})
    if not acceptable(delta,stress=False):
        return dict(item,reason='NC reference mismatch')
    return dict(item,accepted=True,reason='ok')


def evaluate(phase, rows):
    if phase=='reference':
        return dict(eligible=rows[0]['accepted'])
    if phase=='explore':
        # No substitution for the predeclared D/C6 pair if another arm looks faster.
        selected=[r for r in rows if r['mode'] in ('D','C6')]
        if len(selected)!=4 or {(r['mode'],r['warm']) for r in selected}!={
                (mode,warm) for mode in ('D','C6') for warm in (True,False)}:
            raise ValueError('incomplete D/C6 exploration')
        return dict(eligible=all(r['accepted'] for r in selected))
    pairs=[sorted(rows[i:i+2],key=lambda r:r['mode']!='D') for i in range(0,len(rows),2)]
    if (any(len(pair)!=2 or pair[0]['mode']!='D' or pair[1]['mode']!=('F' if phase.endswith('F') else 'C6')
            for pair in pairs) or sum(a['index']==0 for a,b in pairs)!=len(pairs)//2):
        raise ValueError('non-independent or unbalanced NC pair')
    if not all(r['accepted'] for r in rows):
        return dict(hold=True,planned=None,passed=False,reason='not all runs qualify')
    if phase.startswith('pilot'):
        return plan_pairs('NC',[(a['wall_s'],b['wall_s']) for a,b in pairs])
    result=timing(pairs)
    return dict(result,passed=result['high_s']<0)


def analyse(root, work=None):
    out=root/'nc'
    props=None
    identity=None
    records=[]
    for phase in PHASES:
        path=root/'launch'/('Fe64-'+phase+'.json')
        if not path.exists():
            continue
        registered=load(path)
        base='bin/'+registered['binary']+'/'
        hashes=registered['files']
        if (hashes!=manifest(root/'launch'/('binaries-'+registered['binary']+'.sha256')) or
            registered['source']!=digest(root/'inputs/Fe64k2max360.dat')):
            raise ValueError('NC registration mismatch')
        results=[]
        for trial in registered['trials']:
            tag=trial['tag']
            saved=out/(tag+'.json.gz')
            if work and (work/'nc'/tag/'result.json.gz').exists():
                row=audit(work/'nc'/tag,trial)
                if saved.exists() and unpack(saved)!=row:
                    raise ValueError('changed NC archive')
                pack(saved,row)
            if not saved.exists():
                continue
            row=unpack(saved)
            libraries={k.removeprefix(base+'lib/'):v for k,v in hashes.items() if k.startswith(base+'lib/')}
            if (any(row[k]!=trial[k] for k in ('tag','mode','seed','inputs')) or
                row['executable']!=hashes[base+'openmx'] or row['materials']!=registered['materials'] or
                not libraries or row['libraries']!=libraries):
                raise ValueError('changed NC job')
            fields=[row[k] for k in ('executable','libraries','materials','ranks','threads')]
            if identity is not None and fields!=identity:
                raise ValueError('different NC settings')
            identity=fields
            item=check(row,props)
            if phase=='reference' and item['accepted']:
                props=row['properties']
            results.append(dict(item,**{k:trial[k] for k in ('phase','pair','index','warm')}))
        if results and len(results)==len(registered['trials']):
            dump(out/('Fe64-'+phase+'.json'),evaluate(phase,results))
        records.extend(results)
    if records:
        write_csv(out/'Fe64-trials.csv',records)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--work',type=Path)
    parser.add_argument('--register',choices=PHASES)
    parser.add_argument('--binary',default='pgd')
    args=parser.parse_args()
    if args.register:
        register(args.root,args.register,args.binary)
    else:
        analyse(args.root,args.work)
