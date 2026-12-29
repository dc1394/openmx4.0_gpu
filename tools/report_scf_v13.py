#!/usr/bin/env python3
"""Harvest raw v13 results and independently evaluate the frozen comparisons."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median, mean

from benchmark_adaptive_scf import LIMIT, differences, digest
from benchmark_scf_v10 import schedule
from confirm_scf_v13 import DNA, summarize as confirmations
from design_scf_v10 import AL, CU, FE, SMALL, load
from device_scf_v13 import SERIES, device_stdout, inspect, report_devices, sample_device
from dna_scf_v13 import pilot as dna_pilot, profile as dna_profile, reference as dna_reference
from harvest_scf_v10 import check_screening, harvest, memory_report, timetable
from inputs_scf_v13 import describe
from report_scf_v7 import keywords, records, unpack, write_csv
from report_scf_v10 import (check_launch, compact, dump, good_spin, group, manifest, one,
                            only, paired, reciprocal_storage, session_data, sign_test,
                            spin_component, timing, values)
from validate_scf_v7 import holm, interval
from study_scf_v13 import job_overlap, prestage_replay

SCALARS = ('energy_per_atom', 'force', 'potential', 'stress', 'electrons', 'total_spin', 'local_spin')


def screen(row, opts, source):
    scope = opts.get('scf.adaptive.screening.scope', 'legacy')
    if scope not in ('bulk-metal', 'legacy'):
        if row.get('screening') or row['pulay'] or row.get('votes'):
            raise ValueError('restricted system took screening or adaptive branch')
        return
    check_screening(row, opts, source, describe=describe)


def extra(directory, row, steps):
    """Retain v13-specific diagnostics independently of the v10 parser."""
    log = (directory/'log').read_text(errors='replace')
    opts = keywords((directory/'input.dat').read_text())
    owners=sorted(directory.glob('device-owner.*.log'))
    if owners:
        log=device_stdout(log)
        if (not row['traced'] or row['phase'] not in ('diag','probe') or
                row['session'].split('-')[0] not in SERIES or
                len(owners)!=row['ranks']-1):
            raise ValueError('unexpected owner traces')
        row['trace_sha256']={}
        for i in range(1,row['ranks']):
            path=directory/f'device-owner.{i}.log'
            text=device_stdout(path.read_text(errors='replace'))
            if any(int(e['owner'])!=i for kind in ('scf_grid','basis_probe','basis_save',
                                                   'basis_finish','grid_replay')
                   for e in records(text,'<'+kind+'> ')):
                raise ValueError('misassigned device trace')
            row['trace_sha256'][path.name]=digest(path)
            log+='\n'+text
        row.update(memory_report(log))
    sample_device(log,row,steps)
    if row['system']=='DNA':
        dna_profile(directory,row)
    for key in ('scope', 'filter', 'fixed'):
        events = list(records(log, '<scf_'+key+'>'))
        if events:
            row['scf_'+key] = events
    scope = opts.get('scf.adaptive.screening.scope')
    if scope:
        entry, = row['scf_scope']
        if (int(entry['allowed']) != (scope == 'bulk-metal') or
                float(entry['model']) != describe((directory/'input.dat').read_text())['model_electrons']):
            raise ValueError('incorrect screening eligibility')
    f = float(opts.get('scf.adaptive.screening.floor', 0))
    if f and float(one(row['scf_filter'])['floor']) != f:
        raise ValueError('wrong screening floor')
    if 'scf.adaptive.fixedwidths' in opts:
        requested = list(map(float, opts['scf.adaptive.fixedwidths'].split()))
        history = row['scf_fixed']
        if (len(history)<2 or int(history[-1]['limited_components'])<0 or
                any([float(e['request']),float(e['request_m'])]!=requested for e in history[:-1])):
            raise ValueError('missing fixed-width evidence')


def registered(root):
    launch = root/'launch'
    booked=set()
    files=[launch/(name+'.sha256') for name in ('initial','supplement','mixed','dna')]
    if (launch/'tiles-order.txt').exists():
        files.append(launch/'tiles.sha256')
    for registration in [*files,*sorted(launch.glob('confirm-*.sha256'))]:
        for path, expected in manifest(registration).items():
            if digest(root/path) != expected:
                raise ValueError('modified registration '+path)
    for path in sorted(launch.glob('*order*.txt')):
        if path.name.startswith('confirm-') and not path.with_name(
                path.name.removesuffix('-order.txt')+'.sha256').is_file():
            raise ValueError('missing follow-up registration')
        for line in path.read_text().splitlines():
            tag,expected,*order=line.split()
            specpath=root/'specs'/(tag+'.json')
            if tag in booked or digest(specpath)!=expected:
                raise ValueError('duplicate or altered registration '+tag)
            spec=load(specpath)
            if tag.startswith('ReplayTiles-') and spec!=load(root/'specs'/(tag.replace('ReplayTiles-','ReplayGrid-')+'.json')):
                raise ValueError('modified replay physics')
            if (['/'.join(map(str,item)) for item in schedule(spec)]!=order or
                    digest(root/'inputs'/(spec['system']+'.dat'))!=spec['sha256']):
                raise ValueError('changed input or randomized order '+tag)
            booked.add(tag)
    materials = manifest(root/'materials.sha256')
    inputs = manifest(root/'probes.sha256')
    for name, sha in manifest(launch/'extra-materials.sha256').items():
        if materials.setdefault(name, sha)!=sha:
            raise ValueError('conflicting PAO/VPS hashes '+name)
    for item in load(launch/'holdout.json'):
        inputs['inputs/'+item['system']+'.dat'] = item['sha256']
    binaries = manifest(root/'binaries.sha256')
    for path in sorted(launch.glob('binaries-*.sha256')):
        for name, sha in manifest(path).items():
            if binaries.setdefault(name, sha)!=sha:
                raise ValueError('conflicting binary hashes '+name)
    def verify(tag, session, rows, files):
        if tag not in booked:
            raise ValueError('unregistered session '+tag)
        if tag.startswith(('Cpu-', 'Small-')):
            variant = 'intel10'
        elif tag.startswith(('Native-', 'Iron-', 'DNA-', DNA+'-')):
            variant = 'v10b'
        elif tag.startswith('ReplayTiles-'):
            variant = 'pge'
        elif tag.split('-')[0] in SERIES:
            variant = 'warm1'
        else:
            variant = 'v13a'
        check_launch(tag, session, rows, files, variant=variant, split_expected=False)
    return session_data(root, resources=(materials, binaries, inputs), launch=verify)


def acceptable(delta, *, stress=True):
    required=(k for k in SCALARS if stress or k!='stress')
    return (all(delta[k] is not None and math.isfinite(delta[k]) for k in required)
            and all(v is None or 0<=v<=LIMIT[k] for k,v in delta.items()))


def strict(row, target):
    return (row['precision']=='Native' and row['converged'] and row['last_residual']<=1.e-10 and
            not row.get('out_of_scope') and (row['system']!=FE or good_spin(row,target)))


def references(root, old, rows, meta):
    target = load(root/'iron-target.json')
    refs = {}
    frozen = manifest(root/'launch/references.sha256')
    frozen.update(manifest(root/'launch/references-extra.sha256'))
    for path, sha in frozen.items():
        if digest(old/path)!=sha:
            raise ValueError('modified reference '+path)
        if not path.startswith('sessions/'):
            if digest(root/path)!=sha:
                raise ValueError('modified target')
            continue
        session = unpack(old/path)
        ref = one(session['rows'], job='ref-Strict')
        if not strict(ref, target):
            raise ValueError('unqualified v10 reference '+path)
        sys = ref['system']
        if sys=='Al24slabk2T600':
            sys='Al24slabV15'
        if digest(root/'inputs'/(sys+'.dat'))!=session['meta']['spec']['sha256']:
            raise ValueError('reference input drift '+sys)
        for m in meta.values():
            if m['spec']['system']==sys and m['materials']!=session['meta']['materials']:
                raise ValueError('reference material drift '+sys)
        refs[sys]=dict(ref, session='v10/'+ref['session'])
    qualified = {}
    if any(r['system']=='DNA' for r in rows):
        refs['DNA']=dna_reference(root,old.parent/'rtx5080_scf_v7_20261224',meta)
    for (name,), batch in group(only(rows,phase='ref'),'system').items():
        candidates = sorted((r for r in batch if r['label']=='Strict' and strict(r,target)),
                            key=lambda r:r['session'])
        if not candidates:
            continue
        ref = candidates[0]
        refs[name] = ref
        # Preserve both references. Do not drop a disagreeing or missing control.
        other = only(batch, label='Ordinary')
        qualified[name] = (len(other)==1 and other[0]['converged'] and not other[0].get('out_of_scope')
                           and acceptable(differences(other[0],ref)))
    for row in rows:
        name = row['system']
        ref = refs.get(name)
        row['target_spin'] = good_spin(row,target) if name==FE else None
        row['scope'] = not row.get('out_of_scope',False)
        row['ref'] = ref['session']+'/'+ref['job'] if ref else None
        row['ref_verified'] = qualified.get(name, ref is not None)
        row['delta'] = differences(row,ref) if ref else {}
        row['accurate'] = acceptable(row['delta'],stress=name!='DNA') if ref else None
        row['accepted'] = (row['ref_verified'] and row['converged'] and row['scope']
                           and row['target_spin'] is not False and row['accurate'] is True)
        row['timed'] = row['phase'] in ('t1','t2')
        row['standard'] = row['timed'] or row['phase']=='warm'
        row['history_bytes'] = reciprocal_storage(row)
        row['class'] = row['session'].split('-')[0]
        row['product_path'] = '+'.join(str(p) for p,k in ((4,'four'), (5,'five'), (7,'seven'))
                                       if row['product_totals'].get(k)) or 'none'
    return refs


def delta(b, a):
    return b-a if b is not None and a is not None else None


def middle(rows,k):
    return median(values(rows,k)) if rows and None not in values(rows,k) else None


def summary(rows):
    for (name,method,label), batch in group(rows, 'system','class','label').items():
        std = only(batch,standard=True)
        runs = only(batch,timed=True)
        diag = only(batch,phase='diag')
        row = dict(system=name, series=method,label=label,history=batch[0]['history'],
                   history_MiB=batch[0]['history_bytes']/2**20,
                   diagnostics=len(diag), n_standard=len(std), n_timed=len(runs),
                   accepted=sum(values(std,'accepted')),success=sum(values(runs,'accepted')),
                   path_fail=len(std)-sum(values(std,'scope')), unconverged=len(std)-sum(values(std,'converged')),
                   different_spin=values(std,'target_spin').count(False),
                   inaccurate=values(std,'accurate').count(False),unverified=values(std,'ref_verified').count(False))
        for key in ('N5','N6','N8'):
            row[key] = middle(diag,key)
        for key in ('steps','r','wall_s','last_residual','mixing_s','diagonalization_s'):
            row['median_'+key] = middle(runs,key)
        if runs:
            row['mean_s']=mean(values(runs,'wall_s'))
        yield row


def precision_report(root,rows):
    """Do not let a small error on a successful subset hide failed trials."""
    checks=[]
    for (series,system,label),batch in group(only(rows,standard=True),'class','system','label').items():
        for metric in SCALARS:
            measured=[r for r in batch if r['delta'].get(metric) is not None]
            verified=[r for r in measured if r['accepted']]
            def worst(subset):
                return max((r['delta'][metric] for r in subset),default=None)
            checks.append(dict(series=series,system=system,label=label,observable=metric,
                               limit=LIMIT[metric],standard=len(batch),measured=len(measured),
                               accepted=len(verified),max_measured=worst(measured),
                               max_accepted=worst(verified),
                               exceeds=sum(r['delta'][metric]>LIMIT[metric] for r in measured)))
    if checks:
        write_csv(root/'accuracy.csv',checks)
    controls=[]
    target=load(root/'iron-target.json')
    for (system,),batch in group(only(rows,phase='ref'),'system').items():
        tests=sorted(only(batch,label='Strict'),key=lambda r:r['session'])
        other=one(batch,label='Ordinary')
        # A tighter threshold is triggered by a missing qualifying reference.
        # Never select the reference that happens to best fit a measurement.
        chosen=next((r for r in tests if strict(r,target)),None)
        levels=[int(r['session'].split('-')[0][-1]) for r in tests]
        if levels!=list(range(1,len(levels)+1)):
            raise ValueError('skipped reference level '+system)
        retry=f'Ref{len(levels)+1}-{system}' if chosen is None and len(levels)<3 else None
        controls.append(dict(system=system,iterations=' '.join(str(r['steps']) for r in tests),
            residuals=' '.join(str(r['last_residual']) for r in tests),
            chosen=chosen['session'] if chosen else None,verified=other['ref_verified'],
            second_control=other['case'],other_converged=other['converged'],
            other_residual=other['last_residual'],next_session=retry,
            **{k:other['delta'].get(k) for k in SCALARS}))
    if controls:
        write_csv(root/'reference-checks.csv',controls)


def comparisons(root, rows, meta):
    stats, record = [], []
    for series,sys,control,alternative,n in [
            ('Cpu',AL,'A','NS',12),('Small',SMALL,'A','NS',1),('Small',SMALL,'A','FE',1),
            ('Small',SMALL,'NS','FE',1),
            *[('Native',AL,a,b,4) for a,b in [('A15','NS15'),('A15','NS7'),('NS15','NS7')]],
            *[('Native',CU,a,b,4) for a,b in [('A12','NS12'),('A30','NS30'),('A12','A30'),
                                               ('A12','NS7'),('A30','NS7'),('NS12','NS7'),('NS30','NS7')]]]:
        runs = only(rows,system=sys, **{'class':series})
        standard = only(runs,standard=True)
        if not standard:
            continue
        pairs = paired(standard,meta,(control,alternative))
        labels = dict(series=series,system=sys,control=control,alternative=alternative)
        for a,b in pairs:
            record.append(dict(**labels,session=a['session'],control_first=a['index']<b['index'],
                               a_s=a['wall_s'],b_s=b['wall_s'],delta_s=b['wall_s']-a['wall_s'],
                               valid=a['accepted'] and b['accepted']))
        stats0 = timing(pairs)
        if len(pairs)<n:
            # Do not turn monitoring into sequential hypothesis testing.
            stats0.update(low_s=None,high_s=None,p=None)
        diag = only(runs,phase='diag')
        a6,b6 = [middle(only(diag,label=l),'N6') for l in (control,alternative)]
        rates = [middle(list(column),'r') for column in zip(*pairs)]
        dr = delta(*reversed(rates))
        passed = all(r['accepted'] for r in standard if r['label'] in (control,alternative))
        complete = len(pairs)==n
        if series=='Cpu' and complete and sum(a['index']<b['index'] for a,b in pairs)!=n//2:
            raise ValueError('unbalanced CPU comparison')
        improved = bool(complete and passed and dr is not None and dr>=.05 and
                        None not in (a6,b6) and b6<a6)
        stats.append(dict(**labels,**stats0,required=n,complete=complete,all_valid=passed,
                          N6_a=a6,N6_b=b6,r_a=rates[0],r_b=rates[1],delta_r=dr,
                          rate_pass=improved,
                          primary_pass=(improved and stats0['high_s'] is not None and stats0['high_s']<0)
                          if series=='Cpu' else None))
    if stats:
        write_csv(root/'paired.csv', record)
        write_csv(root/'statistics.csv', stats)


def magnetic_test(root, rows, meta):
    from scipy.stats import binomtest
    runs = only(rows, **{'class':'Iron'})
    if not runs:
        return
    output, ps = [], []
    for alt in ('NS','K2S'):
        pairs = paired(runs,meta,('A1',alt))
        wins = sum(b['accepted'] and not a['accepted'] for a,b in pairs)
        losses = sum(a['accepted'] and not b['accepted'] for a,b in pairs)
        both = [(a,b) for a,b in pairs if a['accepted'] and b['accepted']]
        p = float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.
        ps.append(p)
        output.append(dict(alt=alt,n=len(pairs),success_a1=len(both)+losses,success_alt=len(both)+wins,
                           wins=wins,losses=losses,both=len(both),
                           neither=len(pairs)-wins-losses-len(both),
                           mean_a1_both_s=mean(a['wall_s'] for a,b in both) if both else None,
                           mean_alt_both_s=mean(b['wall_s'] for a,b in both) if both else None))
    for out, p, adjusted in zip(output, ps, holm(ps)):
        # No repeated testing during acquisition.
        if out['n']==16:
            out.update(p=p,holm=adjusted,supported=out['wins']>out['losses'] and adjusted<.05)
    write_csv(root/'iron-confirmation.csv',output)


def si64(root,old):
    """Use only previously reported A7/NS7 timings, never a new timing."""
    sessions=manifest(root/'launch/si64.sha256')
    for name,sha in sessions.items():
        if digest(old/name)!=sha:
            raise ValueError('changed historical Si64 session')
    ref=one(unpack(old/'sessions/Ref1-Si64k2.json.gz')['rows'],job='ref-Strict')
    pairs=[]
    for i in range(1,5):
        batch=unpack(old/f'sessions/Overhead-{i}.json.gz')['rows']
        if not all(r['precision']=='Cpu' and r['system']=='Si64k2' and r['history']==7 and
                   r['converged'] and acceptable(differences(r,ref)) for r in batch if r['phase']!='diag'):
            raise ValueError('Si64 historical control mismatch')
        pairs.append((one(batch,job='t1-A'),one(batch,job='t1-NS')))
    per_step=[(a['mixing_s']/a['steps'],b['mixing_s']/b['steps']) for a,b in pairs]
    diffs=[1000*(b-a) for a,b in per_step]
    bounds=interval([1000*(b-1.01*a) for a,b in per_step])[0]
    result=dict(source='v10/Overhead-1..4',wall=timing(pairs),mix_ms=mean(diffs),
                mix_ms_ci95=interval(diffs)[0],over_1percent_ms_ci95=bounds,
                within_1percent=bool(bounds is not None and bounds[1]<0))
    dump(root/'si64-v10.json',result)


def widths(root, rows, timelines):
    fixed, components, summaries = [], [], []
    target=load(root/'iron-target.json')
    for r in only(rows,system=FE):
        directions=dict(moment=r['total_spin'][2],total_error=math.dist(r['total_spin'],target['total_spin']),
                        max_site_error=max(math.dist(a,b) for a,b in zip(r['spins'],target['spins'])))
        key=dict(session=r['session'],label=r['label'],phase=r['phase'])
        record=dict(**key,**directions,steps=r['steps'],N6=r['N6'],N8=r['N8'],
                    converged=r['converged'],magnetic_target=r['target_spin'],accepted=r['accepted'])
        if r.get('scf_fixed'):
            events = r['scf_fixed'][:-1]
            fixed.extend(dict(**key,**event) for event in events)
            record.update(limited_components=int(r['scf_fixed'][-1]['limited_components']),
                          requests=len(events), cap=sum(int(e['capped']) for e in events),
                          fallback=sum(int(e['fallback']) for e in events),
                          release=sum(int(e['released']) for e in events))
        summaries.append(record)
        if r['phase']=='diag':
            for j,event in enumerate(timelines[r['session'],r['job']],1):
                if 'spin_norm' in event:
                    components.append(spin_component(r['label'],j,event))
    if summaries:
        write_csv(root/'iron.csv',summaries)
    if fixed:
        write_csv(root/'fixed-widths.csv',fixed)
    if components:
        write_csv(root/'iron-components.csv',components)
    diag=only(summaries,phase='diag')
    if len(diag)==10:
        k2=one(diag,label='K2S')
        separation=[]
        for name in ('Fixed20','Fixed40','Fixed80','K0S','K1S','K2RS','A1','A2','NS'):
            test=one(diag,label=name)
            separation.append(dict(control=name,
                                   delta_N6_K2S=delta(k2['N6'],test['N6']),
                                   delta_N8_K2S=delta(k2['N8'],test['N8'])))
        write_csv(root/'width-comparisons.csv',separation)


def floor_results(root,rows):
    result=[]
    for (name,), batch in group(only(rows,**{'class':'Floor'}),'system').items():
        diag = only(batch,phase='diag')
        a6=one(diag,label='A')['N6']
        for label in ('A','FE','L05','L15'):
            r=one(diag,label=label)
            std=only(batch,label=label,standard=True)
            result.append(dict(system=name,label=label,N6=r['N6'],N8=r['N8'],delta_N6=delta(r['N6'],a6),
                               valid=all(x['accepted'] for x in std),scope=r['scope'],
                               seconds=one(std,timed=True)['wall_s']))
    if result:
        write_csv(root/'floor.csv',result)
    if len(result)==16:
        summary=[]
        for label in ('FE','L05','L15'):
            change=only(result,label=label)
            bulk=one(change,system='Al64k2T600')['delta_N6']
            slab=[e['delta_N6'] for e in change if e['system']!='Al64k2T600']
            complete=all(r['scope'] and r['valid'] for r in only(result,label='A')+change)
            summary.append(dict(label=label,complete=complete,bulk=bulk,slab=slab,
                                passed=complete and None not in [bulk,*slab] and bulk<0 and max(slab)<=2))
        dump(root/'floor-evaluation.json',summary)


def screening_comparable(batch):
    """Four-product full bases count for N6 only (v13, pp. 6, 17, 19).

    Do not clear the out-of-scope marker or reclassify any timing as
    a five-product solve. Require the same path across all four methods.
    """
    paths={r['product_path'] for r in batch}
    if len(paths)!=1 or not paths.issubset({'4','5'}):
        return False
    for r in batch:
        counts=r['product_totals']
        if (r['precision']!='Mixed' or not r['band_gpu'] or r['workspace_warnings']
                or counts.get('failed') or counts.get('seven') or
                counts['corrections']!=2*(counts['four']+counts['five'])):
            return False
        if r['standard'] and (not r['converged'] or not r['ref_verified'] or
                              not r['accurate'] or r['F']<2):
            return False
    return True


def holdout(root,rows):
    """One sign per new metal, independent of the number of MPS rounds."""
    registration=load(root/'launch/holdout.json')
    results=[]
    for (name,),batch in group(only(rows,**{'class':'Hold'}),'system').items():
        trial=one(registration,system=name)
        if len(batch)!=16:
            raise ValueError(name+': incomplete comparison')
        comparable=screening_comparable(batch)
        diag=only(batch,phase='diag')
        base=one(diag,label='A')
        fe=one(diag,label='FE')
        for label in ('A','FE','Rule','Scoped'):
            row=one(diag,label=label)
            measured=only(batch,label=label,timed=True)
            s=row.get('screening') or {}
            choice=int(s.get('selected',0)) if label in ('Rule','Scoped') else int(label=='FE')
            if label=='Scoped' and trial['group']=='limit' and choice:
                raise ValueError(name+': scoped screen outside bulk')
            interpreted = [bool(int((r.get('screening') or {}).get('applied',0))) for r in only(batch,label=label)]
            results.append(dict(system=name,group=trial['group'],scope=trial['scope'],label=label,
                                S_FE=trial['S_FE'],threshold=trial['S_FE']>=.8,
                                ratio=float(s['thermal'])/float(s['free_k2']) if int(s.get('rule',0)) else None,
                                N6=row['N6'],N8=row['N8'],delta_A=delta(row['N6'],base['N6']),
                                delta_FE=delta(row['N6'],fe['N6']),selected=choice,
                                updates=int(s.get('applied',0)),same_path=all(a==choice for a in interpreted),
                                products=row['product_path'],screening_comparable=comparable,
                                in_scope=row['scope'],all_accepted=all(r['accepted'] for r in only(batch,label=label,standard=True)),
                                avg_s=mean(values(measured,'wall_s'))))
    if not results:
        return
    write_csv(root/'holdout.csv',results)
    evaluation=[]
    for label in ('FE','Rule','Scoped'):
        metal=only(results,group='bulk',label=label)
        if len(metal)!=10:
            continue
        delta6=values(metal,'delta_A')
        score=sign_test(delta6)
        path=all(x['all_accepted'] and x['in_scope'] and x['same_path']
                 for x in metal+only(results,group='bulk',label='A'))
        count=sum(values(metal,'selected'))
        comparable=all(x['screening_comparable'] and x['same_path']
                       for x in metal+only(results,group='bulk',label='A'))
        meets=bool(not score['missing'] and score['p'] is not None and
                   score['p']<.05 and score['fewer']>score['more'] and max(delta6)<=2)
        evaluation.append(dict(**score,label=label,selected=count,discriminates=0<count<len(metal),
                               upper_threshold=sum(values(metal,'threshold')),valid=path,
                               pass_A=path and meets,comparable=comparable,pass_N6=comparable and meets,
                               four_products=[x['system'] for x in metal if x['products']=='4']))
    limits=[]
    if len(only(results,group='limit'))==24:
        for label in ('Rule','Scoped'):
            relevant=only(results,group='limit',label=label)
            baseline=only(results,group='limit',label='FE')
            cases=[x['system'] for x in baseline if x['delta_A'] is not None and x['delta_A']>=3]
            gain=[x['system'] for x in baseline if x['delta_A'] is not None and x['delta_A']<0]
            saved=[x['system'] for x in relevant if x['system'] in cases and
                   x['delta_A'] is not None and x['delta_A']<=2]
            lost=[x['system'] for x in relevant if x['system'] in gain and
                  x['delta_FE'] is not None and x['delta_FE']>0]
            complete=all(x['all_accepted'] and x['in_scope'] and x['same_path'] and x['N6'] is not None
                         for x in relevant+baseline+only(results,group='limit',label='A'))
            comparable=all(x['screening_comparable'] and x['same_path'] and x['N6'] is not None
                           for x in relevant+baseline+only(results,group='limit',label='A'))
            limits.append(dict(label=label,at_risk=cases,saved=saved,missed=lost,complete=complete,
                               comparable=comparable,
                               protected_N6=(len(cases)==len(saved)) if comparable and cases else None,
                               protected=(len(cases)==len(saved)) if complete and cases else None))
    dump(root/'holdout-evaluation.json',dict(metals=evaluation,limits=limits))


def analyse(root, old):
    rows, steps, meta = registered(root)
    if not rows:
        return
    refs = references(root,old,rows,meta)
    for row in rows:
        inspect(row,steps[row['session'],row['job']])
    report_devices(root,rows,steps)
    write_csv(root/'trials.csv',map(compact,rows))
    write_csv(root/'summary.csv',summary(rows))
    precision_report(root,rows)
    comparisons(root,rows,meta)
    magnetic_test(root,rows,meta)
    si64(root,old)
    prestage_replay(root,old)
    widths(root,rows,steps)
    floor_results(root,rows)
    holdout(root,rows)
    dna_pilot(root,only(rows, **{'class':'DNA'}),meta)
    confirmations(root,rows,meta)
    print(len(meta),'starts,',len(rows),'runs,',len(refs),'references')


def completed(work,root):
    for path in sorted((work/'runs').glob('*/runs.json')):
        tag=path.parent.name
        if (root/'sessions'/(tag+'.json.gz')).exists():
            continue
        jobs=load(path)
        if len(jobs)==len(load(path.parent/'metadata.json')['order']):
            yield tag


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--v10',type=Path)
    p.add_argument('--work',type=Path,help='read new completed sessions from raw logs')
    p.add_argument('--tags',nargs='+')
    args=p.parse_args()
    if args.work:
        for tag in args.tags or completed(args.work,args.root):
            print(tag,harvest(args.work,args.root,tag,audit=screen,extra=extra),flush=True)
        timetable(args.work,args.root)
        job_overlap(args.work,args.root)
        with (args.root/'timetable.csv').open() as stream:
            if any(float(r['overlap_s']) or r['other'] for r in csv.DictReader(stream)):
                raise ValueError('overlapping sessions')
    analyse(args.root,args.v10 or args.root.parent/'rtx5080_scf_v10_20261226')


if __name__=='__main__':
    main()
