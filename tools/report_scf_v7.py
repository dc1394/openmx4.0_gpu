#!/usr/bin/env python3
"""Prepare a DIISK DNA probe and report paired complete SCFs from one experiment."""
import argparse
import csv
import hashlib
import math
import random
import gzip
import json
from pathlib import Path
import re
import statistics

from benchmark_adaptive_scf import LIMIT, differences, digest
from benchmark_scf_v3 import detailed_output, shared_fp64
from scf_trace import read_trace
from summarize_scf_v3 import load_runs


def dna_probe(text):
    """Preserve the original geometry, precision policy and convergence parameters."""
    for key,value in [('System.Name','probe'), ('DATA.PATH',None), ('scf.eigen.lib',None),
                      ('scf.Mixing.Type','rmm-diisk'), ('level.of.stdout','2')]:
        text, n = re.subn(r'^'+re.escape(key)+r'[ \t]+.*$', key+' '+value if value else '',
                          text, flags=re.M|re.I)
        if n!=1:
            raise ValueError(f'expected one {key} in cghelgeo.dat')
    if re.search(r'^\s*scf\.(Adaptive\S*|fp32\.enable|gemmul8\.enable)\s', text, re.I|re.M):
        raise ValueError('precision and experiment settings belong to the harness')
    return text


def counts(row):
    n, first = row.get('steps'), row.get('first')
    if first is None:
        return None, None
    if not isinstance(first,int) or not 1<=first<=n:
        raise ValueError('invalid confirmation index')
    return first-1, n-first+1


def write_csv(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def pack(path, obj):
    data = json.dumps(obj, allow_nan=False, separators=(',', ':')).encode()
    path.write_bytes(gzip.compress(data, mtime=0))


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def keywords(text):
    return {k.lower(): v.strip().lower() for k,v in re.findall(
        r'^[ \t]*((?:scf|level)\.[^ \t\n]+)[ \t]+([^#\n]+)', text, re.M|re.I)}


def expected_order(meta):
    if meta['reference']!='fp64' or not meta['single_reference']:
        raise ValueError('expected a single full FP64 reference')
    if meta.get('compare_baseline'):
        controls={'baseline','baseline9'}
        if (not controls.intersection(meta['cases']) or 'shared_fp64' in meta or
                meta['candidate']==meta['baseline'] or
                meta['executables']!={k:('baseline' if k in controls or k=='fp64' else 'candidate')
                                      for k in meta['settings']}):
            raise ValueError('inconsistent cross-build experiment')
    elif meta['candidate']!=meta['baseline'] or meta.get('baseline_libraries')!=meta.get('candidate_libraries'):
        raise ValueError('different binaries in a single-build comparison')
    rng = random.Random(meta['seed'])
    for r in range(-meta['warmup'],meta['repeats']):
        labels = list(meta['cases'])
        if r==0:
            labels.extend(meta.get('first_round_extra', []))
        rng.shuffle(labels)
        if r==-meta['warmup'] and 'shared_fp64' not in meta:
            labels.insert(0,meta['reference'])
        for index,label in enumerate(labels):
            yield (r,index,label)


def minimum_g2(log):
    # Only reconstruct from printed reciprocal axes in orthogonal d8a728c3
    # probes. For a skew cell use the native minimum over the actual FFT.
    axes = [list(map(float,row.split(','))) for row in re.findall(r'^R[ABC] = (.*)$',log,re.M)[:3]]
    if len(axes)!=3 or any(len(row)!=3 for row in axes):
        return None
    if any(abs(sum(a*b for a,b in zip(row,col)))>1.e-14
           for i,row in enumerate(axes) for col in axes[:i]):
        return None
    return min(sum(a*a for a in row) for row in axes)


def records(log, prefix):
    for line in re.findall(prefix+r'[^\n<]+', log):
        yield dict(re.findall(r'(\w+)=(\S+)', line))


def stop_record(log, row):
    """Keep the actual final decision separate from rounded per-step output."""
    pattern=(r'<DFT> +SCF (unconverged|converged) after (\d+) steps \(limit (\d+)\), '
             r'residual ([^,]+), scf\.criterion ([^,]+), \|delta Uele\| ([^,\s]+)')
    records=re.findall(pattern,log)
    if len(records)!=1:
        raise ValueError('expected one SCF stop record')
    state,steps,limit,residual,criterion,delta=records[0]
    if row['steps']!=int(steps) or row['converged']!=(state=='converged'):
        raise ValueError('inconsistent SCF stop record')
    return dict(scf_limit=int(limit),criterion=float(criterion),last_residual=float(residual),
                last_delta_Uele=float(delta))


def trajectory(log, count, traced):
    steps = {i:{} for i in range(1,count+1)}
    if traced:
        _, steps = read_trace(log)
        if len(steps)!=count:
            raise ValueError('trace length changed')
    else:
        for fit in records(log,r'<adaptive_scf> mix='):
            steps[int(fit['step'])]['step']=fit
    for rec in records(log,r'<scf_profile> stop='):
        steps[int(rec['stop'])]['stop_end']=rec
    for rec in records(log,r'<scf_verify> step='):
        steps[int(rec['step'])]['verify']=rec
    for rec in records(log,r'<adaptive_scf> path_step='):
        steps[int(rec['path_step'])]['path']=rec
    energies = re.findall(r'<DFT> +Uele += *(\S+)', log)
    changes = re.findall(r'<DFT> +Uele += *\S+ +dUele += *(\S+)',log)
    norms = re.findall(r'<DFT> +NormRD += *(\S+)', log)
    if len(energies)!=count or len(changes)!=count or len(norms)!=count:
        raise ValueError('incomplete Uele, dUele or NormRD history')
    g2 = minimum_g2(log)
    for i,step in steps.items():
        step.update(Uele=energies[i-1],dUele=changes[i-1],NormRD=norms[i-1])
        fit, path, stop = step.get('step'),step.get('autopath'),step.get('stop_end',{})
        if fit and g2 and not path:
            k2 = 4*math.pi*float(fit['nu_T'])
            step.update(estimated_S=k2/(k2+g2),estimated_min_g2=g2)
        if path:
            pulay=step['pulay']
            if int(path['fit'])!=bool(fit) or path['fit']!=path['response_sums']:
                raise ValueError(f'{i}: inconsistent fit count')
            if path['B']!=stop['norm_after'] or any(path[k]!=pulay[k] for k in ('alpha','screen2')):
                raise ValueError(f'{i}: decision disagrees with update')
            if not fit and (path['alpha']!=path['alpha0'] or float(path['screen2']) or
                            float(stop['scan_s']) or float(stop['response_sum_s'])):
                raise ValueError(f'{i}: skipped fit still active')
            if path['valid']=='1' and int(path['spectrum_step'])!=i:
                raise ValueError(f'{i}: stale spectrum')
            if path['valid']=='1' and float(step.get('grid',{}).get('S_eff',-1))>float(path['S'])+1.e-12:
                raise ValueError(f'{i}: effective suppression exceeds S')
    return list(steps.values())


def density_digest(raw, ranks):
    # Use the binary restart density also at level.of.fileout 0 (DNA).
    files = sorted((raw/'probe_rst').glob('probe.crst[0-9]*_*_0'))
    if files:
        if len(files)%ranks:
            raise ValueError('missing density rank')
        return hashlib.sha256(''.join(digest(f) for f in files).encode()).hexdigest()
    if (raw/'probe.tden.cube').is_file():
        return digest(raw/'probe.tden.cube')


def fft_grid(log):
    shapes={tuple(map(int,v)) for v in re.findall(
        r'Num\. of grids of a-, b-, and c-axes\s*=\s*(\d+),\s*(\d+),\s*(\d+)',log)}
    if len(shapes)!=1 or min(next(iter(shapes)))<1:
        raise ValueError('expected one fixed FFT grid')
    return next(iter(shapes))


def route(events, requested):
    result = {}
    stops = [s.get('stop_end',{}) for s in events]
    if any('five' in s for s in stops):
        if not all('five' in s for s in stops):
            raise ValueError('missing completion counters')
        for key in ('four','five','seven','warm','corrections','failed','cold_retry','retry'):
            result[key]=sum(int(s[key]) for s in stops)
        if requested not in (5,7) or result['seven' if requested==5 else 'five']:
            raise ValueError('unexpected product path')
        result['activated']=bool(result['five']+result['seven'])
        for k in ('total','mix_s','diag_s','retry_s','occupation_s','derivative_s','thermal_s',
                  'allocation_s','kerker_s','vote_s','grid_min_s','scan_s','response_sum_s','predict_s'):
            if k in stops[0]:
                result[k]=math.fsum(float(s[k]) for s in stops)
    paths=[s['autopath'] for s in events if 'autopath' in s]
    decisions=[s['path'] for s in events if 'path' in s]
    if decisions:
        result['last_path']=decisions[-1]['selected']
        result['skipped']=sum(d['fit']=='0' for d in decisions)
    if paths:
        result['response_sums']=sum(int(r['response_sums']) for r in paths)
        result['vetoes']=sum(int(r['veto']) for r in paths)
    fits=[(i,s['step']) for i,s in enumerate(events,1) if 'step' in s]
    result['changes']=' '.join(str(i) for i,r in fits if float(r['alpha'])!=float(r['alpha0']))
    for key in ('release','fallback','forced','natural'):
        if fits and key in fits[0][1]:
            result[key]=sum(int(r[key]) for _,r in fits)
    screens=[float(r['screen2']) for s in events
             for r in [s.get('path',s.get('pulay',s.get('step',{})))] if 'screen2' in r]
    if screens:
        result['screened']=sum(v>0 for v in screens)
    for key in ('S','rho','S_eff'):
        samples=[float(value) for s in events for value in
                 [s.get('autopath',{}).get(key,s.get('grid',{}).get(key,
                  s.get('estimated_S') if key=='S' else None))] if value is not None and float(value)>=0]
        if samples:
            result[key+'_median']=statistics.median(samples)
    return result


def autopath_evidence(log, events, settings):
    mode=settings.get('scf.adaptive.autopath','off')
    decisions=[(i,s['path'],s.get('autopath')) for i,s in enumerate(events,1) if 'path' in s]
    totals=list(records(log,r'<adaptive_scf> autopath_updates='))
    if mode=='off':
        if decisions or totals:
            raise ValueError('unexpected automatic path')
        return {}
    if not totals or not decisions:
        return dict(autopath_inactive=True,out_of_scope=True)
    summary,=totals
    screened=settings.get('scf.adaptive.chargescreening')=='on'
    fits=[]
    choices=[]
    for i,d,trace in decisions:
        expected=d['selected'] if mode=='on' else ('K0S' if screened else 'K0')
        if d['reason']=='disagreement':
            expected='A'
        if d['applied']!=expected:
            raise ValueError(f'{i}: applied path does not match {mode}')
        if d['applied']=='K0S' and not screened:
            raise ValueError(f'{i}: screen enabled without permission')
        if (d['fit']=='0')!=(d['applied']=='A') or (d['applied']!='K0S' and float(d['screen2'])):
            raise ValueError(f'{i}: inconsistent response work')
        if trace:
            names=('A','K0','K0S')
            if (int(trace['mode'])!=(2 if mode=='on' else 1) or
                    trace['fit']!=d['fit'] or trace['locked']!=d['locked'] or
                    names[int(trace['applied'])]!=d['applied'] or names[int(trace['path'])]!=d['selected'] or
                    float(trace['screen2'])!=float(d['screen2']) or int(trace['opportunities'])>4):
                raise ValueError(f'{i}: path diagnostic does not match executed step')
        if d['fit']=='1':
            fits.append(i)
        if d['reason']=='selected':
            choices.append(d['selected'])
    if (int(summary['autopath_updates'])!=len(decisions) or
            int(summary['skipped'])!=len(decisions)-len(fits)):
        raise ValueError('inconsistent path totals')
    return dict(**{key:int(v) for key,v in summary.items() if key!='skipped'},
                first_fit=fits[0] if fits else None,chosen=' '.join(choices),
                disagreements=sum(d['reason']=='disagreement' for i,d,t in decisions),
                fallback_reason=next((d['reason'] for i,d,t in decisions
                                      if i==int(summary['retired_step']) or d['reason']=='timeout'),None))


def physics_reference(session, meta, rows):
    if 'shared_fp64' not in meta:
        return rows[0]
    name=meta['shared_fp64']['session']
    if name in ('','.','..') or Path(name).name!=name or name==session.name:
        raise ValueError('expected a sibling reference session')
    return shared_fp64(session.parent/name,meta)[0]


def archive(directory, target):
    """Check order, original input, actual path, cutoffs and physical limits."""
    meta=json.loads((directory/'metadata.json').read_text())
    rows=load_runs(directory)
    if list(expected_order(meta))!=[(r['round'],r['index'],r['label']) for r in rows]:
        raise ValueError(f'{directory}: incomplete startup or changed order')
    ref=physics_reference(target,meta,rows)
    inputs, traces={}, {}
    for row in rows:
        label=row['label']
        job=f"{row['round']:03d}-{label}"
        raw=directory/job
        if (raw/'input.dat').exists():
            data=(raw/'input.dat').read_text()
            identifier=digest(raw/'input.dat')
            if inputs.setdefault(label,data)!=data or identifier!=row.setdefault('input_sha256',identifier):
                raise ValueError(f'{raw}: changed input')
        if 'error' in row:
            continue
        if row.get('converged') and ref.get('converged'):
            delta=differences(row,ref)
            if delta!=row.get('delta') or row['accepted']!=all(v is None or v<=LIMIT[k] for k,v in delta.items()):
                raise ValueError(f'{raw}: inconsistent physics')
        elif row['accepted']:
            raise ValueError(f'{raw}: unconverged comparison')
        settings=keywords(data)
        echoed=keywords((raw/'probe.out').read_text(errors='replace'))
        for key,value in settings.items():
            if echoed.get(key)!=value:
                raise ValueError(f'{raw}: expected {key} {value}, saw {echoed.get(key)}')
        log=(raw/'log').read_text(errors='replace')
        # Older sessions predate per-case metadata. Use the binary's
        # own environment report, independently of the case label.
        env=dict(re.findall(r'^ +(OPENMX_(?:EIGEN_REFINE(?:_PRODUCTS)?|CUSOLVER_EMULATION))=(\d+)',log,re.M))
        if any(env.get(key)!=value for key,value in meta.get('case_environment',{}).get(label,{}).items()):
            raise ValueError(f'{raw}: environment differs from the executable report')
        baseline=meta.get('compare_baseline') and label in ('baseline','baseline9')
        if baseline and (env or any(k.startswith('scf.adaptive') for k in settings)):
            raise ValueError(f'{raw}: unexpected overrides on the baseline')
        if not baseline and label!='fp64' and ('OPENMX_EIGEN_REFINE_PRODUCTS' not in env or 'OPENMX_EIGEN_REFINE' in env):
            raise ValueError(f'{raw}: invalid product request')
        if label=='fp64':
            if (any(settings[k]!='off' for k in ('scf.fp32.enable','scf.gemmul8.enable')) or
                    any(env[k]!='0' for k in ('OPENMX_CUSOLVER_EMULATION','OPENMX_EIGEN_REFINE'))):
                raise ValueError('missing native FP64 control')
        info=detailed_output(raw/'log')
        if any(k in row and row[k]!=v for k,v in info.items()):
            raise ValueError(f'{raw}: altered log')
        row.update(info,**stop_record(log,row))
        if abs(row['Utot']-row['energy'])>1.e-10 or 'UH0' not in row:
            raise ValueError(f'{raw}: cannot verify unadjusted energy')
        traced=settings.get('scf.adaptive.trace')=='on'
        profile=settings.get('scf.adaptive.profile')=='on'
        verify=settings.get('scf.adaptive.verifyupdate')=='on'
        products=int(env.get('OPENMX_EIGEN_REFINE_PRODUCTS',0))
        if products and any(int(p)!=products for p in re.findall(r'OPENMX_EIGEN_REFINE_PRODUCTS=(\d+)',log)):
            raise ValueError('inconsistent requested product count')
        timeline=trajectory(log,row['steps'],traced)
        if verify and not any('verify' in r for r in timeline):
            raise ValueError('missing mixed-density fingerprint')
        traces[job]=timeline
        grid=fft_grid(log)
        row.update(log_sha256=digest(raw/'log'),density_sha256=density_digest(raw,meta['ranks']),
                   fft='x'.join(map(str,grid)),grid_size=math.prod(grid),
                   trace=traced,profile=profile,verify=verify,products=products,
                   band_gpu=bool(re.search(r'<Band> +Solving the eigenvalue problem \(GPU-accelerated\)',log)),
                   fp32_solve='<eigen_refine_gpu> FP32 full solve' in log,
                   mixing=settings['scf.mixing.type'],spin=settings['scf.spinpolarization'],
                   kgrid=settings['scf.kgrid'],start=settings['scf.mixing.startpulay'],
                   every=settings['scf.mixing.everypulay'],history=settings['scf.mixing.history'],
                   **route(timeline,products),**autopath_evidence(log,timeline,settings))
        if settings.get('scf.adaptive.countproducts')=='on':
            totals,=records(log,r'<scf_products> four=')
            for k,v in totals.items():
                if (traced or profile) and row.get(k)!=int(v):
                    raise ValueError(f'{raw}: product total inconsistent with per-step {k}')
                row[k]=int(v)
            if row['seven' if products==5 else 'five']:
                raise ValueError('unexpected product count')
            row['activated']=bool(row['five']+row['seven'])
        if row['mixing']!='rmm-diisk' or not row['band_gpu'] or (products and row.get('activated') is False):
            row['out_of_scope']=True
    target.mkdir(parents=True,exist_ok=True)
    (target/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    for name,obj in [('runs',rows),('inputs',inputs),('steps',traces)]:
        pack(target/(name+'.json.gz'),obj)
    return rows


def jobs(session):
    meta=json.loads((session/'metadata.json').read_text())
    rows=load_runs(session)
    if list(expected_order(meta))!=[(r['round'],r['index'],r['label']) for r in rows]:
        raise ValueError(f'{session}: changed order')
    inputs=unpack(session/'inputs.json.gz')
    ref=physics_reference(session,meta,rows)
    for row in rows:
        if 'input_sha256' in row and hashlib.sha256(inputs[row['label']].encode()).hexdigest()!=row['input_sha256']:
            raise ValueError(f'{session}: changed saved input')
        if row.get('converged') and ref.get('converged') and not row.get('error'):
            delta=differences(row,ref)
            if delta!=row['delta'] or row['accepted']!=all(v is None or v<=LIMIT[k] for k,v in delta.items()):
                raise ValueError(f'{session}: inconsistent comparison')
        elif row['accepted']:
            raise ValueError(f'{session}: unconverged or erroneous comparison')
        m,f=counts(row)
        phase=('reference' if row['label']==meta['reference'] else 'warmup' if row['round']<0 else
               'trace' if row.get('trace') else 'profile' if row.get('profile') else
               'verify' if row.get('verify') else 'timed')
        job=dict(session=session.name,system=Path(meta['input']).stem,phase=phase,M=m,F=f,
                 product_path=product_path(row),
                 band_diisk=row.get('mixing')=='rmm-diisk' and bool(row.get('band_gpu')),
                 **{k:v for k,v in row.items() if not isinstance(v,(list,dict))},
                 **{'delta_'+k:row.get('delta',{}).get(k) for k in LIMIT})
        yield job


def product_path(row):
    """An executed mixer is not evidence of using the requested OA products."""
    if row.get('error'):
        return 'unknown'
    if row['label']=='fp64':
        return 'fp64'
    if 'activated' not in row:
        return 'uncounted'
    used=[n for n,k in [(4,'four'),(5,'five'),(7,'seven')] if row[k]]
    if any(n not in (4,row['products']) for n in used):
        raise ValueError('inconsistent product request')
    return '+'.join(str(n) for n in used) or 'none'


def grouped(rows, key):
    groups={}
    for row in rows:
        groups.setdefault(row[key],[]).append(row)
    return groups


def overview(rows):
    for label,batch in grouped(rows,'label').items():
        out=dict(session=batch[0]['session'],system=batch[0]['system'],phase=batch[0]['phase'],label=label,
                 n=len(batch),accepted=sum(r['accepted'] for r in batch),
                 inactive=sum(bool(r.get('out_of_scope')) for r in batch),
                 band_diisk=sum(r['band_diisk'] for r in batch),
                 product_paths=' '.join(sorted({r['product_path'] for r in batch})),
                 unconverged=sum(r.get('converged') is False for r in batch),
                 failed=sum(bool(r.get('error')) for r in batch))
        for key in ('steps','M','F','wall_s','mixing_s','diagonalization_s','peak_device_MiB',
                    'changed','screened','skipped','four','five','seven','corrections','S_median','rho_median'):
            values=[r.get(key) for r in batch]
            if None not in values:
                out.update({key+'_mean':statistics.mean(values),key+'_min':min(values),key+'_max':max(values)})
                if key=='wall_s':
                    out['wall_s_median']=statistics.median(values)
        for k in LIMIT:
            out['max_'+k]=max((r['delta_'+k] for r in batch if r['delta_'+k] is not None),default=None)
        yield out


def first_difference(a, b, keys):
    for i,(left,right) in enumerate(zip(a,b),1):
        if any(left.get(k)!=right.get(k) for k in keys):
            return i
    return min(len(a),len(b))+1 if len(a)!=len(b) else None


def update_difference(left, right):
    a=[s.get('verify',{}) for s in left]
    b=[s.get('verify',{}) for s in right]
    result=dict(first_density=first_difference(a,b,['history','density']))
    for field in ('mixed_rms','change_rms'):
        diffs=[abs(float(x[field])-float(y[field])) for x,y in zip(a,b) if field in x and field in y]
        result['max_delta_'+field]=max(diffs,default=None)
    return result


def contrasts(rows, steps):
    # A screening pair is a descriptive observation, not an independent startup.
    for index,group in grouped(rows,'round').items():
        labels={r['label']:r for r in group}
        ref=next((k for k in ('baseline','A5','A7','B5','K0S-5') if k in labels),None)
        pairs=[(k,ref) for k in labels if k!=ref and ref]
        pairs.extend((a,b) for a,b in [('NS','N0'),('B5','N0'),('K0S-5','B5'),('K0S','K0'),
                                      ('K0S-L9','L9-7'),('K0S-L9','K0S'),('N0P','A5P'),
                                      ('Auto5','L9-5'),('Auto5L9','L9-5'),('K0S-5L9','L9-5'),
                                      ('Auto5L9','K0S-5L9'),('Single5','Auto5'),('Single5','K0S-5'),
                                      ('Auto5','K0S-5'),('Shadow5','K0S-5'),('A5T','A5'),
                                      ('Auto5V','A5V'),('Shadow5V','K0S-5V'),('Auto5P','A5P'),
                                      ('Auto5','NS'),('Auto5L9','NSL9'),('NSL9','L9-5'),
                                      ('Auto5L9','baseline9'),('L9-5','baseline9'),('K0S-5L9','baseline9')]
                     if a in labels and b in labels and (a,b) not in pairs)
        for a,b in pairs:
            x,y=labels[a],labels[b]
            row=dict(session=x['session'],system=x['system'],round=index,candidate=a,control=b,
                     phase_x=x['phase'],phase_y=y['phase'],accepted=x['accepted'] and y['accepted'])
            if 'wall_s' in x and 'wall_s' in y and not (x.get('error') or y.get('error')):
                left,right=(steps[f'{index:03d}-{label}'] for label in (a,b))
                row.update(delta_s=x['wall_s']-y['wall_s'],delta_steps=x['steps']-y['steps'],
                           first_Uele=first_difference(left,right,['Uele']),
                           first_NormRD=first_difference(left,right,['NormRD']),
                           final_density_equal=x['density_sha256']==y['density_sha256'] if x['density_sha256'] else None,
                           delayed=x['wall_s']>=1.3*y['wall_s'])
                for field in ('Uele','NormRD'):
                    row['max_delta_'+field]=max((abs(float(i[field])-float(j[field]))
                                                  for i,j in zip(left,right)),default=None)
                if x['verify'] and y['verify']:
                    row.update(update_difference(left,right))
            yield row
        keys=('K0S-5','B5','NS','N0')
        if all(key in labels and 'wall_s' in labels[key] for key in keys):
            def interaction(field):
                a,b,c,d=(labels[key][field] for key in keys)
                return (a-b)-(c-d)
            yield dict(session=group[0]['session'],system=group[0]['system'],round=index,
                       candidate='interaction',control='',accepted=all(labels[k]['accepted'] for k in keys),
                       delta_s=interaction('wall_s'),delta_steps=interaction('steps'))


def summarize(output):
    records,summary,paired=[],[],[]
    seen=set()
    for session in sorted((output/'sessions').iterdir()):
        if not session.is_dir():
            continue
        meta=json.loads((session/'metadata.json').read_text())
        name=meta['environment']['CUDA_MPS_PIPE_DIRECTORY']
        if not name or name in seen:
            raise ValueError('duplicate or missing MPS startup')
        seen.add(name)
        rows=list(jobs(session))
        records.extend(rows)
        measured=[r for r in rows if r['phase'] not in ('warmup','reference')]
        summary.extend(overview(measured))
        paired.extend(contrasts(measured,unpack(session/'steps.json.gz')))
    write_csv(output/'jobs.csv',records)
    write_csv(output/'summary.csv',summary)
    write_csv(output/'paired.csv',paired)
    print(len(seen),'startups',len(records),'total jobs',sum(r['n'] for r in summary),
          'measurements',sum(r['n']-r['accepted'] for r in summary),'out of tolerance or failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    prepare=sub.add_parser('prepare')
    prepare.add_argument('input',type=Path)
    prepare.add_argument('output',type=Path)
    report=sub.add_parser('archive',help='add completed startups and regenerate the tables')
    report.add_argument('output',type=Path)
    report.add_argument('directories',nargs='*',type=Path)
    args=parser.parse_args()
    if args.action=='prepare':
        args.output.write_text(dna_probe(args.input.read_text()))
    else:
        for directory in args.directories:
            archive(directory,args.output/'sessions'/directory.name)
        summarize(args.output)
