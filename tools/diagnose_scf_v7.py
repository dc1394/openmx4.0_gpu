#!/usr/bin/env python3
"""Cross-check optional SCF diagnostics separately from the primary wall times."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

from benchmark_adaptive_scf import digest, differences, LIMIT, parse
from report_scf_v7 import (contrasts, density_digest, grouped, jobs, keywords, pack,
                           trajectory, unpack, write_csv)
from scan_scf_autopath import choose


def density_delta(left, right, ranks, grid):
    """Compare the actual (per-spin density - atomic density) restart arrays."""
    import numpy as np
    maximum = squares = 0.
    size = 0
    for rank in range(ranks):
        name = f'probe.crst0_{rank}_0'
        a, b = (np.fromfile(path/'probe_rst'/name, dtype='<f8') for path in (left,right))
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f'invalid restart density at rank {rank}')
        size += len(a)
        if len(a):
            d = a-b
            maximum = max(maximum,float(np.abs(d).max()))
            squares += float((d*d).sum())
    if size != grid:
        raise ValueError(f'expected {grid} samples, got {size}')
    return maximum,math.sqrt(squares/size)


def density(session, raw):
    """Use the uncompressed job directories only for the actual array comparisons."""
    ranks=json.loads((session/'metadata.json').read_text())['ranks']
    steps=unpack(session/'steps.json.gz')
    rows=[r for r in jobs(session) if r['phase'] not in ('warmup','reference')]
    if any(r.get('spin')!='off' or r.get('error') for r in rows):
        raise ValueError('requires completed nonmagnetic jobs')
    paths={}
    for r in rows:
        key=f"{r['round']:03d}-{r['label']}"
        folder=raw/key
        if not r['density_sha256'] or density_digest(folder,ranks)!=r['density_sha256']:
            raise ValueError('restart data differs from the archived job')
        paths[key]=folder
    table=[]
    for pair in contrasts(rows,steps):
        x=pair['candidate']
        y=pair['control']
        if not y:
            continue
        left,right=[f"{pair['round']:03d}-{name}" for name in (x,y)]
        table.append((left,right,pair['accepted']))
    first=next((r for r in rows if r['round']==0 and r['label']=='A5'),None)
    for r in rows:
        if r['label']=='A5' and r['round'] and first:
            table.append((f"{r['round']:03d}-A5",'000-A5',r['accepted'] and first['accepted']))
    for x,y,passed in table:
        maximum,rms=density_delta(paths[x],paths[y],ranks,rows[0]['grid_size'])
        yield dict(session=session.name, candidate=x,control=y,accepted=passed,
                   max_abs=maximum,rms=rms)


def bound(steps, points, g2, ratio):
    """Post hoc necessary checks for stage 2a. Never simulate a new orbit here."""
    if not g2>0 or points<=0 or ratio<0:
        raise ValueError('invalid nonmagnetic bound')
    r0=None
    initial_release=None
    largest=0.
    possible=[]
    resumed=[]
    seconds=communication=prediction=0.
    for i,event in enumerate(steps,1):
        if 'step' not in event:
            continue
        fit=event['step']
        if int(fit.get('reject',0))&1:
            continue
        residual=float(event.get('autopath',fit)['r'])
        if not residual>0:
            continue
        end=event['stop_end']
        b=float(end['norm_after'])
        if b<0:
            continue
        upper=8*math.pi/g2*math.sqrt(b/points)
        if residual>upper*(1+1e-6) or not math.isfinite(upper):
            raise ValueError(f'response exceeds bound at step {i}')
        largest=max(largest,residual/upper)
        if r0 is None:
            r0=residual
            continue
        natural=int(fit.get('natural',residual<=r0*ratio))
        if not initial_release and natural:
            initial_release=i
            continue
        if initial_release and upper<=r0*ratio*(1-1e-6):
            if not natural:
                raise ValueError('inconsistent release')
            possible.append(i)
            seconds+=float(end.get('scan_s',0))
            communication+=float(end.get('response_sum_s',0))
            prediction+=float(end.get('predict_s',0))
        elif possible and possible[-1]==i-1:
            resumed.append(i)
    return dict(r0=r0,release=initial_release,max_r_over_upper=largest,
                eligible=len(possible),eligible_steps=' '.join(map(str,possible)),
                resume_steps=' '.join(map(str,resumed)),scan_in_window_s=seconds,
                sum_in_window_s=communication,predict_in_window_s=prediction)


def factorial(rows):
    """Paper's width x screening contrasts, all in the same order block."""
    labels=('A5','N0','NS','B5','K0S-5')
    groups=grouped((r for r in rows if r['phase']=='timed' and r['label'] in labels),'round')
    for index,group in groups.items():
        by_label={r['label']:r for r in group}
        if set(by_label)!=set(labels):
            continue
        if len(group)!=5 or len({r['session'] for r in group})!=1:
            raise ValueError('ambiguous factorial block')
        valid=all(r['accepted'] and r['band_diisk'] for r in group)
        products=sorted({r['product_path'] for r in group})
        eligible=valid and len(products)==1 and products[0] in ('4','5')
        out=dict(session=group[0]['session'],round=index,products=' '.join(products),
                 accepted=valid,eligible=eligible)
        if eligible:
            if by_label['N0']['changed'] or by_label['NS']['changed'] or (
                    by_label['N0']['screened'] or by_label['B5']['screened']):
                raise ValueError('unexpected width or screening intervention')
            for key in ('wall_s','steps'):
                a,n,s,b,k=(by_label[label][key] for label in labels)
                out.update({effect+'_'+key:value for effect,value in (
                    ('estimator',n-a),('width',b-n),('screen_nominal',s-n),('screen_adaptive',k-b),
                    ('width_screened',k-s),('interaction',(k-b)-(s-n)))})
        yield out


def possible_savings(session):
    """Bound only on unshielded, fixed-path, trace-free profile runs.

    Per-step maxima can come from different ranks. The collective includes
    time waiting on the grid scan. Report these separately, never as a speedup.
    """
    profiles=[r for r in jobs(session) if r['phase']=='profile' and r['label'] in ('B5P','N0P')]
    if not profiles:
        return
    series=unpack(session/'steps.json.gz')
    inputs=unpack(session/'inputs.json.gz')
    for row in profiles:
        label=row['label']
        name=f"{row['round']:03d}-{label}"
        opt=keywords(inputs[label])
        if row.get('error') or row['spin']!='off' or not row['band_diisk']:
            continue
        if opt.get('scf.adaptive.chargescreening','off')!='off' or row.get('screened'):
            raise ValueError('2a does not apply to screened runs')
        steps=series[name]
        g2=next((s.get('estimated_min_g2') for s in steps if 'step' in s),None)
        if not g2:
            continue
        values=bound(steps,row['grid_size'],g2,float(opt.get('scf.adaptive.releaseratio',.005)))
        pct=100/row['wall_s']
        yield dict(session=session.name,job=name,accepted=row['accepted'],forced=label=='N0P',
                   fits=row['pulay'],wall_s=row['wall_s'],full_scan_pct=pct*row['scan_s'],
                   eligible_scan_pct=pct*values['scan_in_window_s'],
                   eligible_sum_pct=pct*values['sum_in_window_s'],**values)


def thermal_bounds(x):
    """Bracket the exact ratio using 0 <= D(T) <= 2 D(2T) per level."""
    denom=float(x['d2t'])
    if not denom>0:
        return {}
    e=float(x['omitted'])/denom
    rho=float(x['dt'])/denom
    return dict(rho_partial=rho,rho_min=rho/(1+e),rho_max=(rho+2*e)/(1+e),
                rel_tail=e,rho_width=2*e/(1+e))


def thermal(base,extra):
    """Matched pre-Pulay samples. A fresh SCF is a sensitivity check, not an exact tail sum."""
    jobs_by_name=[next(r for r in jobs(d) if r['phase']=='trace' and r['label']=='A5')
                  for d in (base,extra)]
    data=[unpack(d/'steps.json.gz')['000-A5'] for d in (base,extra)]
    meta=[json.loads((d/'metadata.json').read_text()) for d in (base,extra)]
    for key in ('sha256','candidate','threads','ranks'):
        if meta[0][key]!=meta[1][key]:
            raise ValueError('changed thermal control')
    for i,(a,b) in enumerate(zip(*data),1):
        x,y=a.get('autopath'),b.get('autopath')
        if not x or not y:
            continue
        if x['basis']!=y['basis'] or int(y['bands'])<int(x['bands']):
            raise ValueError('incompatible spectra')
        ref=float(y['d2t'])
        yield dict(system=jobs_by_name[0]['system'],step=i,accepted=all(r['accepted'] for r in jobs_by_name),
                   bands=x['bands'],extra=y['bands'],basis=x['basis'],rho=x['rho'],rho_extra=y['rho'],
                   omitted=x['omitted'],d2t=x['d2t'],d2t_extra=y['d2t'],
                   **thermal_bounds(x),
                   rel_delta=abs(float(x['d2t'])-ref)/ref if ref>0 else None,
                   delta_Uele=abs(float(a['Uele'])-float(b['Uele'])))


def secants(series):
    """Fit the raw secants before applying a thermal prior or clipping."""
    ridge=1.e-24
    for i,event in enumerate(series,1):
        if 'secants' not in event:
            continue
        names=('long','middle','short','plane','axis')
        bands=event['secants']['bands'].split(':')
        if len(bands)!=len(names):
            raise ValueError('incomplete secant statistics')
        for name,band in zip(names,bands):
            xx,mxr,prior,r2=map(float,band.split(','))
            if not all(math.isfinite(v) for v in (xx,mxr,prior,r2)) or min(xx,prior,r2)<0:
                raise ValueError('invalid secant statistics')
            valid=xx>=100*ridge
            yield dict(step=i,band=name,residual=math.sqrt(r2),dx=math.sqrt(xx),
                       fit=mxr/(xx+ridge) if valid else None,prior=prior/xx if valid else None)


def events(session,band_rows):
    """Do not conflate Pulay and response rows, or forced and natural releases."""
    series=unpack(session/'steps.json.gz')
    inputs=unpack(session/'inputs.json.gz')
    traced=[row for row in jobs(session) if row['phase']=='trace']
    for row in traced:
        label=row['label']
        name=f"{row['round']:03d}-{label}"
        parameters=keywords(inputs[label])
        steps=series[name]
        detail=dict(session=session.name,job=name,accepted=row['accepted'])
        for sample in secants(steps):
            band_rows.append(dict(**detail,**sample))
        values=defaultdict(list)
        for i,event in enumerate(steps,1):
            if 'step' not in event:
                continue
            fit=event['step']
            path=event.get('autopath',{})
            grid=event.get('grid',{})
            for key in ('nu_T','sum_abs_c','history_error'):
                if key in fit:
                    values[key].append(float(fit[key]))
            for key in ('S','rho'):
                value=float(path.get(key,event.get('estimated_S',-1)))
                if value>=0:
                    values[key].append(value)
            for key in ('low_n','plane','plane_D','normal','normal_D','S_eff'):
                if key in grid and float(grid[key])>=0:
                    values[key].append(float(grid[key]))
            if i>1 and 'step' in steps[i-2] and float(fit['r'])>0 and float(fit['prior_q'])>0:
                values['r_over_prior'].append(float(fit['r'])/float(fit['prior_q']))
        for key,v in values.items():
            detail.update({key+'_n':len(v),key+'_min':min(v),key+'_median':statistics.median(v),
                           key+'_max':max(v)})
        if row['spin']=='off' and parameters.get('scf.adaptive.chargescreening','off')=='off':
            g2=next((float(s['autopath']['min_g2']) if 'autopath' in s else s.get('estimated_min_g2')
                     for s in steps if 'step' in s),None)
            if g2 and g2>0:
                detail.update(bound(steps,row['grid_size'],g2,
                                    float(parameters.get('scf.adaptive.releaseratio',.005))))
        yield detail


def summaries(rows):
    """Same-step medians. A weak signal drops both the fit and its prior."""
    by_key=defaultdict(list)
    for r in rows:
        by_key[r['session'],r['job'],r['band']].append(r)
    for (session,job,band),batch in by_key.items():
        valid=[r for r in batch if r['fit'] is not None]
        yield dict(session=session,job=job,band=band,accepted=batch[0]['accepted'],
                   samples=len(batch),resolved=len(valid),
                   fit=statistics.median(r['fit'] for r in valid) if valid else None,
                   prior=statistics.median(r['prior'] for r in valid) if valid else None,
                   residual_start=batch[0]['residual'],residual_last=batch[-1]['residual'],
                   residual_max=max(r['residual'] for r in batch))


def costs(session):
    segments=('derivative_s','allocation_s','kerker_s','scan_s','response_sum_s','predict_s',
              'grid_min_s','vote_s','thermal_s','occupation_s','mix_s','diag_s')
    for index,rows in grouped((r for r in jobs(session) if r['phase'] in ('timed','profile')),
                              'round').items():
        data={r['label']:r for r in rows}
        for a,b in [('A5','N0'),('A5P','N0P'),('A5','A5P'),('N0','N0P'),('A5P','Auto5P')]:
            if a not in data or b not in data:
                continue
            x,y=data[a],data[b]
            if x.get('error') or y.get('error'):
                continue
            delta=y['wall_s']-x['wall_s']
            out=dict(session=session.name, round=index, control=a,candidate=b,
                     accepted=x['accepted'] and y['accepted'],same_stop=(x['steps'],x['first'])==
                     (y['steps'],y['first']),wall_s=x['wall_s'],delta_s=delta,
                     percent=100*delta/x['wall_s'],mixing_s=y['mixing_s']-x['mixing_s'])
            if x.get('profile') and y.get('profile'):
                for field in segments:
                    out[field]=y[field]-x[field]
                out['scan_percent']=100*y['scan_s']/x['wall_s']
            yield out


def window_result(events, opt):
    """Reconstruct the initial lock only, using the orbit actually taken.

    A shadow path can diverge from the ordinary-width prefix on its first
    iteration. Use its own samples rather than carrying over the A5 choice.
    """
    s1,s2=(float(opt['scf.adaptive.autopath.s'+k]) for k in ('1','2'))
    single=opt.get('scf.adaptive.autopath.single')=='on'
    screening=opt.get('scf.adaptive.chargescreening')=='on'
    sample=[]
    reasons=[]
    for i,event in enumerate(events,1):
        if 'path' not in event:
            continue
        x=event['autopath']
        d=event['path']
        if d['reason']=='disagreement' or int(x['veto']):
            return dict(decision='veto',lock=i)
        b=float(x['B'])
        if not sample and not (0<=b<=1 and int(event['pulay']['rows'])>=2):
            if int(d['locked']) or int(x['opportunities']):
                raise ValueError('premature path selection')
            continue
        sample.append({k:float(x[k]) for k in ('B','S','rho','valid','derivative')})
        reasons.append(d['reason'])
        if int(x['opportunities'])!=len(sample) or len(sample)>4:
            raise ValueError('inconsistent decision window')
        if int(d['locked']):
            expected,n=choose(sample,s1,s2,single,screening)
            if n!=len(sample) or expected!=d['selected'] or (
                    d['reason']!='selected' and (d['reason']!='timeout' or n!=4)):
                raise ValueError('choice differs from reconstructed window')
            return dict(decision=expected,lock=i,observations=n,reasons=' '.join(reasons),
                        S_lock=sample[-1]['S'],rho_lock=sample[-1]['rho'])
    return dict(decision='incomplete',observations=len(sample),reasons=' '.join(reasons))


def paths(session):
    rows=[r for r in jobs(session) if r['phase'] not in ('reference','warmup') and r.get('autopath_updates')]
    if not rows:
        return
    series=unpack(session/'steps.json.gz')
    inputs=unpack(session/'inputs.json.gz')
    for row in rows:
        label=row['label']
        name=f"{row['round']:03d}-{label}"
        opt=keywords(inputs[label])
        steps=series[name]
        decision=window_result(steps,opt) if row['trace'] else {}
        if decision.get('lock') and decision['lock']!=row['selected_step']:
            raise ValueError('inconsistent selection step')
        yield dict(session=session.name,job=name,phase=row['phase'],accepted=row['accepted'],
                   mode=opt['scf.adaptive.autopath'],initial=row['chosen'] or row['fallback_reason'],
                   final=row['last_path'],selected=row['selected_step'],retired=row['retired_step'],
                   first_fit=row['first_fit'],fits=row['pulay'],skipped=row['skipped'],
                   votes=row['autopath_updates'],grid_minima=row['grid_minima'],vetoes=row['disagreements'],
                   screen_steps=row['screened'],changes=row['changes'],steps=row['steps'],
                   wall_s=row['wall_s'],**decision)


def replays(root, folder, control):
    """Save observables and trajectories, without the large rank-private snapshots."""
    info=json.loads((folder/'report.json').read_text())
    ref=root/'sessions'/control
    metadata=json.loads((ref/'metadata.json').read_text())
    reference=unpack(ref/'runs.json.gz')[0]
    if (info['input']!=metadata['sha256'] or reference['label']!='fp64' or
            not reference['converged'] or not reference['accepted']):
        raise ValueError('need a matching converged full FP64 reference')
    if not info.get('libraries') or info['libraries']!=metadata.get('candidate_libraries'):
        raise ValueError('reference must use the same core and SIMD libraries')
    for flag in ('ranks','threads'):
        if int(info['command'][info['command'].index('--'+flag)+1])!=metadata[flag]:
            raise ValueError('reference has different parallel layout')
    dest=root/'replay'/folder.name
    dest.mkdir(parents=True,exist_ok=True)
    info.update(reference=control)
    command=info['command']
    first=command.index('--split')+1
    splits=[]
    while first<len(command) and command[first].isdecimal():
        splits.append(int(command[first]))
        first+=1
    if not splits or not any(not c['hold'] for c in info['comparisons']) or (
            set(splits)!={c['split'] for c in info['comparisons'] if c['hold']}):
        raise ValueError('incomplete width probes')
    rows=[]
    checks={}
    branches=[('capture',None)]+[(f"{c['split']}-hold{c['hold']}",c) for c in info['comparisons']]
    if 'direct' in info:
        branches.append((f"{splits[0]}-direct",info['direct']))
    for name,part in branches:
        d=folder/name
        expected=info['capture_log'] if part is None else part['log_sha256']
        if digest(d/'log')!=expected or digest(d/'input.dat')!=info['executed_input']:
            raise ValueError(f'changed {name} input or log')
        raw=parse(d)
        delta=differences(raw,reference)
        ok=raw['converged'] and all(v is None or v<=LIMIT[k] for k,v in delta.items())
        timeline=trajectory((d/'log').read_text(errors='replace'),raw['steps'],True)
        changes=[str(i) for i,s in enumerate(timeline,1) if 'autopath' in s and
                 float(s['pulay']['alpha'])!=float(s['autopath']['alpha0'])]
        counts=(info['capture'] if part is None else part)['products']
        if not counts['five'] or counts['seven'] or counts['four']:
            raise ValueError(f'{name}: need a five-product replay')
        if info['screening']=='off' and any(float(s['pulay']['screen2']) for s in timeline if 'pulay' in s):
            raise ValueError(f'{name}: unexpected charge screening')
        checks[name]=dict(raw=raw,delta=delta,accepted=ok,events=timeline)
        row=dict(job=name,accepted=ok,steps=raw['steps'],**delta)
        row.update(five=counts['five'],corrections=counts['corrections'],changes=' '.join(changes))
        if part is not None and 'hold' in part:
            left,right=part['estimated'],part['replay']
            row.update(split=part['split'],hold=part['hold'],same_density=part['same_density_at_split'],
                       alpha=left[0]['alpha'],nominal=right[0]['alpha'],q=part['q'],q0=part['q0'],
                       gain=part['predicted_5pct'],r_next=left[1]['r'],r_next_replay=right[1]['r'],
                       r_last=left[-1]['r'],r_last_replay=right[-1]['r'],
                       max_delta_band=max(part['abs_delta_band']))
        rows.append(row)
    pack(dest/'runs.json.gz',checks)
    pack(dest/'report.json.gz',info)
    pack(dest/'input.json.gz',(folder/'capture'/'input.dat').read_text())
    write_csv(dest/'summary.csv',rows)


def summarize(root):
    checks=root/'checks'
    checks.mkdir(exist_ok=True)
    folders=sorted(d for d in (root/'sessions').iterdir() if d.is_dir())
    bands=[]
    write_csv(checks/'response.csv',(r for d in folders for r in events(d,bands)))
    write_csv(checks/'secants.csv',bands)
    write_csv(checks/'secants-summary.csv',summaries(bands))
    write_csv(checks/'cost.csv',(r for d in folders for r in costs(d)))
    write_csv(checks/'effects.csv',(r for d in folders for r in factorial(jobs(d))))
    write_csv(checks/'eligible.csv',(r for d in folders for r in possible_savings(d)))
    write_csv(checks/'paths.csv',(r for d in folders for r in paths(d)))
    write_csv(checks/'bands.csv',(r for d in folders if d.name.startswith('Extra-')
                                 for r in thermal(d.with_name(d.name.replace('Extra-','Thermal-',1)),d)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--density',type=Path,nargs='+',help='raw job directories for restart comparisons')
    parser.add_argument('--replay',nargs=2,metavar=('FOLDER','REFERENCE'),
                        help='archive a completed width replay using a reference from this session')
    args=parser.parse_args()
    if args.replay:
        replays(args.root,Path(args.replay[0]),args.replay[1])
    elif args.density:
        (args.root/'checks').mkdir(exist_ok=True)
        for path in args.density:
            write_csv(args.root/'checks'/('density-'+path.name+'.csv'),
                      density(args.root/'sessions'/path.name,path))
    else:
        summarize(args.root)
