#!/usr/bin/env python3
"""Analyse the portable v10 records. No private raw data or GPU is required."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

from benchmark_adaptive_scf import LIMIT, differences, digest
from benchmark_scf_v10 import metrics, schedule
from design_scf_v10 import (AL, CU, FE, MODES, NONMETAL, SI, SMALL, SYSTEMS, load,
                            power_design, registrations)
from report_scf_v7 import unpack, write_csv
from validate_scf_v7 import holm, interval


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False)+'\n')


def group(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def only(rows, **filters):
    return [row for row in rows if all(row.get(k)==v for k,v in filters.items())]


def one(rows, **filters):
    row, = only(rows, **filters)
    return row


def values(rows, k):
    return [row[k] for row in rows]


def distinct(rows, k):
    return '/'.join('NA' if x is None else str(x) for x in dict.fromkeys(values(rows,k)))


def reciprocal_storage(row):
    """Density and residual arrays, summed over ranks. Excludes FFT scratch and Gram."""
    # Same ceil partition and pitch as truncation.c and core/src/mixing_history.cpp.
    dims=list(map(int,row['fft'].split('x')))
    size=math.prod(dims)
    ranks=row['ranks']
    spins={'off':1,'on':2}[row['spin']]
    words=0
    for rank in range(ranks):
        def extent(n):
            n2=size//n
            return n*(((rank+1)*n2+ranks-1)//ranks-(rank*n2+ranks-1)//ranks)
        cb,ca,ab=map(extent,dims)
        words+=max(1,ab,ca,cb)+cb
    return 2*8*(row['history']+2)*spins*words


def center(rows, k):
    v = values(rows,k)
    return median(v) if v and None not in v else None


def sign_test(changes):
    from scipy.stats import binomtest
    faster = sum(x<0 for x in changes if x is not None)
    slower = sum(x>0 for x in changes if x is not None)
    n = faster+slower
    return dict(n=len(changes), fewer=faster, more=slower, tied=changes.count(0),
                missing=changes.count(None),
                p=float(binomtest(faster,n).pvalue) if n else None)


def manifest(path):
    result = {}
    for line in path.read_text().splitlines():
        sha, name = line.split('  ', 1)
        if len(sha) != 64 or name in result:
            raise ValueError('inconsistent file list '+str(path))
        result[name] = sha
    return result


def check_launch(tag, session, rows, binaries, *, variant=None, split_expected=None):
    """Verify the executable, linked core and rank configuration on the study host."""
    spec = session['spec']
    cpu = bool(spec.get('cpu'))
    old = tag.startswith(('Hist-', 'Tune-'))
    variant = variant or ('intel10' if cpu else 'path5' if old else 'v10b')
    prefix = 'bin/'+variant+'/'
    libraries = {key[len(prefix+'lib/'):]:value for key,value in binaries.items()
                 if key.startswith(prefix+'lib/')}
    if (session['binary'] != binaries[prefix+'openmx'] or
            not libraries or session['libraries'] != libraries):
        raise ValueError(f'{tag}: unexpected executable or shared object')
    n = spec['ranks']
    env = session['environment']
    split = env.get('SCF_SPLIT_HOST')=='1'
    if any(env[k]!=v for k,v in [('OMP_NUM_THREADS','2'),('MKL_NUM_THREADS','1'),
                                 ('OPENBLAS_NUM_THREADS','1'),('OMP_DYNAMIC','FALSE')]):
        raise ValueError(f'{tag}: thread settings changed')
    if split_expected is None:
        split_expected = tag.startswith(('Sweep-', 'Ref', 'Blind-','Panel-','Trace-','Replay-','Direction-'))
    if (n==8 and split != split_expected or
            cpu and (n!=4 or env.get('MKL_DYNAMIC')!='FALSE')):
        raise ValueError(f'{tag}: unexpected CPU placement policy')
    if spec['small'] and any(env.get(k)!='1' for k in
                             ('OPENMX_BAND_GPU_SWITCH_NUM','OPENMX_BAND_NONCOL_GPU_SWITCH_NUM')):
        raise ValueError(f'{tag}: missing GPU size override')
    limit = spec.get('concurrent_k')
    cap = None if limit is None else str(limit)
    if env.get('OPENMX_BAND_GPU_MAX_CONCURRENT_K') != cap:
        raise ValueError(f'{tag}: changed k-point concurrency limit')
    expected = []
    for rank in range(n):
        first = 2*rank+(8 if cpu else 0)
        expected.append(f'{rank},{rank+18}' if n==18 or n==8 and split else f'{first},{first+1}')
    for row in rows:
        bindings = row['rank_settings']
        if not bindings and tag.startswith('Hist-'):
            # The initial sweep predates rank-side records.
            continue
        if (len(bindings)!=n or row['rank_proof']!=n or
                [b[1] for b in bindings]!=expected or any(b[2:4]!=['2','1'] for b in bindings)):
            raise ValueError(f'{tag}: unexpected MPI rank or thread binding')
        if cap is not None and any(b[8:] != [cap] for b in bindings):
            raise ValueError(f'{tag}: k-point concurrency limit missing on a rank')


def session_data(root, *, resources=None, launch=check_launch):
    rows, steps, meta = [], {}, {}
    starts = set()
    if resources is None:
        resources = tuple(manifest(root/name) for name in
                          ('materials.sha256', 'binaries.sha256', 'probes.sha256'))
    materials, binaries, inputs = resources
    system_hashes = {}
    for path in sorted((root/'sessions').glob('*.json.gz')):
        tag = path.name.split('.')[0]
        archive = unpack(path)
        session = archive['meta']
        meta[tag] = session
        spec = session['spec']
        system = spec['system']
        schema = root/'specs'/(tag+'.json')
        if (session['limits']!=LIMIT or spec!=load(schema) or digest(schema)!=session['spec_sha256'] or
                digest(root/'inputs'/(system+'.dat'))!=spec['sha256'] or
                inputs['inputs/'+system+'.dat']!=spec['sha256'] or
                system_hashes.setdefault(system, spec['sha256'])!=spec['sha256']):
            raise ValueError(f'{tag}: altered settings, input, or limits')
        launch(tag,session,archive['rows'],binaries)
        if 'replay_of' in spec:
            old=load(root/'specs'/(spec['replay_of']+'.json'))
            if (old['small'] or old.get('cpu') or
                    spec!=dict(old,small=True,replay_of=spec['replay_of'])):
                raise ValueError(f'{tag}: replay changed more than the GPU size cutoff')
        for name,sha in session['materials'].items():
            if materials['DFT_DATA19/'+name]!=sha:
                raise ValueError('material drift: '+name)
        if not spec.get('cpu'):
            mps = session['environment']['CUDA_MPS_PIPE_DIRECTORY']
            if mps in starts:
                raise ValueError('re-used MPS startup')
            starts.add(mps)
        observed = [(r['phase'],r['index'],r['label']) for r in archive['rows']]
        if observed!=list(schedule(spec)):
            raise ValueError('missing or reordered jobs in '+tag)
        for row in archive['rows']:
            job = row['job']
            events = archive['timelines'][job]
            if (len(events)!=row['steps'] or row['session']!=tag or row['system']!=system or
                    row['M']+row['F']!=row['steps'] or row['wall_s']<=0):
                raise ValueError(f'{tag}/{job}: inconsistent SCF records')
            norms = [float(e['NormRD']) for e in events]
            for key,val in metrics(norms,row['start']).items():
                if row[key]!=val:
                    raise ValueError(f'{tag}/{job}: inconsistent {key}')
            if row['phase']=='diag' and (row['criterion']!=1.e-14 or row['scf_limit']!=60):
                raise ValueError('incorrect diagnostic limits')
            steps[tag,job] = events
            rows.append(row)
    return rows, steps, meta


def good_spin(row, target):
    return (len(row['spins']) == len(target['spins']) and
            math.dist(row['total_spin'],target['total_spin'])<=LIMIT['total_spin'] and
            all(math.dist(a,b)<=LIMIT['local_spin'] for a,b in zip(row['spins'],target['spins'])))


def valid_ref(row, target):
    return (row['precision']=='Native' and row['converged'] and not row.get('out_of_scope') and
            (row['system'] in NONMETAL or row['last_residual']<=1.e-10) and
            (row['system']!=FE or good_spin(row,target)))


def references(root, rows, meta, v7):
    refs = {}
    target = load(root/'iron-target.json')
    for row in sorted(rows,key=lambda r:r['session']):
        system = row['system']
        if row['phase']=='ref' and row['label']=='Strict' and valid_ref(row,target):
            refs.setdefault(system,row)
    if any(row['system']=='DNA' for row in rows):
        if not v7:
            raise ValueError('--v7 needed for the unchanged native DNA reference')
        folder = v7/'sessions/Cost-DNA'
        old = load(folder/'metadata.json')
        reference = one(unpack(folder/'runs.json.gz'),label='fp64')
        dna = next(m for m in meta.values() if m['spec']['system']=='DNA')
        if (not reference['converged'] or old['sha256']!=dna['spec']['sha256'] or
                old['materials']!=dna['materials'] or reference['fp32_solve']):
            raise ValueError('DNA reference mismatch')
        refs['DNA'] = dict(reference,session='v7/Cost-DNA', job='-01-fp64')
    for row in rows:
        name = row['system']
        row['target_spin'] = good_spin(row,target) if name==FE else None
        row['scope'] = not row.get('out_of_scope',False)
        ref = refs.get(name)
        row['ref'] = ref['session']+'/'+ref['job'] if ref else None
        row['delta'] = differences(row,ref) if ref else {}
        row['accurate'] = all(v is None or v<=LIMIT[k] for k,v in row['delta'].items()) if ref else None
        row['scf_ok'] = (row['converged'] and row['target_spin'] is not False and
                         row['accurate'] is True)
        row['accepted'] = row['scf_ok'] and row['scope']
        # An all-column refinement has no complementary subspace. Keep
        # its SCF accuracy separate from eligibility for a five-product test.
        row['product_path'] = '+'.join(str(p) for p,k in
                                      ((4,'four'),(5,'five'),(7,'seven'))
                                      if row['product_totals'].get(k)) or 'none'
        row['class'] = row['session'].split('-')[0]
        row['timed'] = row['phase'] in ('t1','t2')
        row['standard'] = row['timed'] or row['phase']=='warm'
    return refs


def compact(r):
    result = {k:r[k] for k in (
        'session','system','phase','index','label','case','precision','ref','accepted','converged',
        'scope','accurate','history','start','interval','N5','N6','N8','r','steps','M','F','last_residual',
        'final_norm','wall_s','mixing_s','diagonalization_s','energy','potential','electrons','target_spin')}
    for k,v in r.items():
        if k not in result and not isinstance(v,(dict,list)):
            result[k]=v
    result['spin_z'] = r['total_spin'][-1]
    result['atoms'] = len(r['atoms'])
    result.update({'delta_'+k:v for k,v in r['delta'].items()})
    result.update({'products_'+k:v for k,v in r['product_totals'].items()})
    result.update({'screen_'+k:v for k,v in r.get('screening',{}).items()})
    return result


def summaries(rows):
    for (session,label), runs in group(rows,'session','label').items():
        measured = only(runs,timed=True)
        standards = only(runs,standard=True)
        d = only(runs,phase='diag')
        if not (d or measured):
            continue
        first = runs[0]
        agg = {key:first[key] for key in ('session','system','label','precision','history','start','interval')}
        agg['history_MiB']=reciprocal_storage(first)/2**20
        agg.update(standard=len(standards),timed=len(measured),converged=sum(values(standards,'converged')),
                   accurate=sum(r['accurate'] is True for r in standards),accepted=sum(values(standards,'accepted')))
        if measured:
            for key in ('N5','N6','N8','steps','M','F','last_residual'):
                agg[key]=distinct(measured,key)
            for key in ('r','wall_s','mixing_s','diagonalization_s','peak_group_rss_MiB','peak_device_MiB'):
                agg[key]=center(measured,key)
        if d:
            diag,=d
            for key in ('steps','last_residual','N5','N6','N8','r','M','F','converged'):
                agg['diag_'+key]=diag[key]
        yield agg


def repeatability(rows):
    """Keep non-arrivals visible, even if only one of the trials missed a target."""
    standards = only(rows, standard=True)
    for (series,system,label), trials in group(standards,'class','system','label').items():
        # Pilots, confirmations, original and replay have distinct series.
        if len(set(values(trials,'input.dat_sha256'))) != 1:
            raise ValueError(f'{series}/{system}/{label}: changed input across repeats')
        out = dict(series=series,system=system,label=label,
                   starts=len(set(values(trials,'session'))),trials=len(trials),
                   converged=sum(values(trials,'converged')),scf_ok=sum(values(trials,'scf_ok')),
                   accepted=sum(values(trials,'accepted')))
        for k in ('N5','N6','N8'):
            samples = values(trials,k)
            out[k] = distinct(trials,k)
            out[k+'_missed'] = samples.count(None)
            out[k+'_repeat'] = ('missed' if all(x is None for x in samples) else
                                'same' if len(set(samples)) == 1 else 'changed')
        for k in ('steps','M','F'):
            out[k] = distinct(trials,k)
        last = values(trials,'last_residual')
        out.update(last_min=min(last),last_max=max(last))
        yield out


def accuracy(rows):
    """Report all standard trials, including failed SCFs and unavailable properties."""
    for (series,), trials in group(only(rows,standard=True),'class').items():
        summary = dict(series=series,trials=len(trials),
                       converged=sum(values(trials,'converged')),
                       accurate=sum(r['accurate'] is True for r in trials),
                       scf_ok=sum(values(trials,'scf_ok')),accepted=sum(values(trials,'accepted')))
        for key, limit in LIMIT.items():
            if key in ('site_occupation','occupation_eigenvalue'):
                continue  # No LDA+U probes in this plan.
            valid = [r for r in trials if r['delta'].get(key) is not None]
            summary[key+'_n'] = len(valid)
            summary[key+'_failed'] = sum(r['delta'][key]>limit for r in valid)
            if valid:
                worst = max(valid,key=lambda r:r['delta'][key])
                summary[key+'_max'] = worst['delta'][key]
                summary[key+'_job'] = worst['session']+'/'+worst['job']
        yield summary


def timing(pairs):
    if not pairs:
        raise ValueError('empty comparison')
    base=[a['wall_s'] for a,b in pairs]
    candidate=[b['wall_s'] for a,b in pairs]
    diffs=[b-a for a,b in zip(base,candidate)]
    ci,p=interval(diffs)
    return dict(n=len(pairs),baseline_s=mean(base),candidate_s=mean(candidate),
                mean_delta_s=mean(diffs),percent=100*mean(diffs)/mean(base),
                sd_s=stdev(diffs) if len(diffs)>1 else None,
                low_s=ci[0] if ci else None,high_s=ci[1] if ci else None,p=p)


def paired(rows, meta, labels=('A','NS')):
    """One contribution per independent session. No warm-ups, no diagnostics."""
    result = []
    starts = set()
    identity = set()
    for (tag,),jobs in group(rows,'session').items():
        timed = only(jobs,timed=True)
        if not timed:
            continue
        if tag in starts or len(set(values(timed,'phase')))!=1:
            raise ValueError('expected exactly one round per independent startup')
        starts.add(tag)
        m=meta[tag]
        keys=('binary','libraries','materials')
        spec = {k:v for k,v in m['spec'].items() if k!='seed'}
        # A diagnostic appended *after* the measured pair does not alter
        # either the warm-up or timing schedule (Si64, first start).
        if spec['rounds'][-1]=='diag':
            spec['rounds']=spec['rounds'][:-1]
        env = {k:v for k,v in m['environment'].items() if not k.startswith('CUDA_MPS_')}
        identity.add(json.dumps([spec,env,*(m[k] for k in keys)],sort_keys=True))
        result.append(tuple(one(timed,label=label) for label in labels))
    if len(identity)>1:
        raise ValueError('configuration changed between starts')
    return result


def matched_rates(probes, steps, end):
    """Compare the four trajectories over the same SCF indices (plan p.21)."""
    first = max(values(probes,'start'))
    rates = {}
    points = {}
    for row in probes:
        key = row['precision']+'_'+row['label']
        seq = steps[row['session'],row['job']]
        sample = metrics([float(x['NormRD']) for x in seq[:end]],first)
        rates[key] = sample['r']
        points[key+'_points'] = sample['points']
    if set(rates) != {'Native_A','Native_NS','Mixed_A','Mixed_NS'}:
        raise ValueError('precision interaction needs four unique trajectories')
    result = dict(system=probes[0]['system'],first=first+1,end=end,**rates,**points)
    if all(v is not None and v>0 for v in rates.values()):
        for mode in ('Native','Mixed'):
            result['D_'+mode] = math.log10(rates[mode+'_NS']/rates[mode+'_A'])
        result['interaction'] = result['D_Mixed']-result['D_Native']
    return result


def independent(root, rows, meta, steps):
    comparisons = []
    for mode in MODES:
        for system in SYSTEMS if mode=='Cpu' else (AL,CU):
            jobs = only(rows, system=system, **{'class':mode})
            if not jobs:
                continue
            pairs = paired(jobs,meta)
            diag = only(jobs,phase='diag')
            count = 2 if mode=='Mixed' and system==CU else 4
            if len(pairs)!=count or not diag:
                continue
            a,b = (one(diag,label=label) for label in ('A','NS'))
            a6,b6 = a['N6'],b['N6']
            samples = [only(jobs,label=label,standard=True) for label in ('A','NS')]
            runs = [list(seq) for seq in zip(*pairs)]
            rates = [center(seq,'r') for seq in runs]
            delta_r = rates[1]-rates[0] if all(r is not None for r in rates) else None
            valid = all(r['accepted'] for seq in samples for r in seq)
            row = dict(mode=mode,system=system,valid=valid,A_h=a['history'],NS_h=b['history'],
                       A_N6=a6,NS_N6=b6,rate_delta=delta_r,
                       residual_pass=(valid and None not in (a6,b6,delta_r) and b6<a6 and delta_r>=.05),
                       **timing(pairs))
            for name,probe,series,sample,rate in zip(('A','NS'),(a,b),runs,samples,rates):
                for key in ('N5','N6','N8'):
                    row[name+'_'+key]=probe[key]
                    row[name+'_standard_'+key]=distinct(sample,key)
                for key in ('steps','M','F','last_residual'):
                    row[name+'_'+key]=distinct(series,key)
                row[name+'_r']=rate
                row[name+'_same_N6']=None not in values(sample,'N6') and len(set(values(sample,'N6')))==1
            if system==AL:
                design=load(root/f'pilot-{mode}.json')
                row.update(design_n=design['planned'],hold=design['hold'])
            comparisons.append(row)
    family = only(comparisons,system=AL)
    if len(family)==3:
        for row,adjusted in zip(family,holm([r['p'] if r['p'] is not None else 1. for r in family])):
            row.update(holm=adjusted,
                       time_pass=(not row['hold'] and row['valid'] and adjusted<.05 and
                                  row['high_s'] is not None and row['high_s']<0))
    write_csv(root/'independent.csv',comparisons)
    matched, before = [], []
    for name in (AL,CU):
        selected=[r for r in rows if r['system']==name and r['class'] in ('Native','Mixed') and
                  r['label'] in ('A','NS') and r['phase']=='diag']
        if len(selected)!=4:
            continue
        matched.append(matched_rates(selected,steps,min(values(selected,'steps'))))
        # Sensitivity only. Contrary to the prediction, some diagnostics
        # switched to FP64, so also exclude those steps from all four fits.
        end = min(values(selected,'M'))
        if end:
            before.append(matched_rates(selected,steps,end))
    write_csv(root/'interaction.csv',matched)
    write_csv(root/'interaction-before.csv',before)
    return comparisons


def residual_change(control, alternative):
    if control is None or alternative is None:
        return None
    return alternative-control


def sweep(root, rows):
    from plan_scf_v10 import GRID, STRENGTHS
    probes = only(rows, phase='diag', **{'class':'Sweep'})
    if len(probes)!=len(GRID)*(1+len(STRENGTHS)):
        return
    data, results = {}, []
    for name in GRID:
        diag = only(probes,system=name)
        table = {r['label']:r['N6'] for r in diag}
        data[name] = table
        entry = dict(system=name,**table)
        for label in ('A', *STRENGTHS):
            standard = only(rows, system=name,label=label,standard=True, **{'class':'Sweep'})
            trials = only(standard,timed=True)
            entry['rate_'+label] = center(trials,'r')
            entry['seconds_'+label] = center(trials,'wall_s')
            entry['products_'+label] = distinct(standard,'product_path')
            entry['converged_'+label] = all(r['converged'] for r in standard)
            entry['accurate_'+label] = (None if any(r['accurate'] is None for r in standard)
                                        else all(r['accurate'] for r in standard))
            entry['accepted_'+label] = all(r['accepted'] for r in standard)
        best = max(('A',*STRENGTHS),key=lambda k: entry['rate_'+k] or -math.inf)
        entry['fastest_rate'] = best
        for arm in ('free','secant','thermal'):
            entry[arm+'_minus_A'] = residual_change(table['A'],table[arm])
        results.append(entry)
    write_csv(root/'sweep.csv', results)
    # Keep both fixed-strength proposals and the best of them visible.
    def delta(names, labels):
        changes = []
        for name in names:
            vals = [data[name][k] for k in labels]
            changes.append(residual_change(data[name]['A'], min(vals) if None not in vals else None))
        return changes
    tests={}
    for label,arms in [('free',['free']),('secant',['secant']),('best',['free','secant'])]:
        shifts=delta(('Al4k3','Al4k3T300','Al4k3cold'),arms)
        decision = ('reject' if any(x is not None and x>=3 for x in shifts) else
                    'support' if all(x is not None and x<=1 for x in shifts) else 'hold')
        tests['H1_'+label] = dict(delta=shifts,decision=decision)
    shifts=delta(('Cu4k5','Cu4k7'),STRENGTHS)
    decision = ('reject' if any(x is not None and x<=-2 for x in shifts) else
                'support' if all(x is not None and x>=0 for x in shifts) else 'hold')
    tests['H2'] = dict(delta=shifts,decision=decision)
    dump(root/'hypotheses.json',tests)


def prospective(root, rows, steps, replay=False):
    findings=[]
    suffix='-gpu' if replay else ''
    replacements={r['system']:r['session'] for r in rows if r['class']=='Replay'}
    if replay and not replacements:
        return
    for probe in registrations(root):
        name,group_name=probe['system'],probe['group']
        tag=('Panel-' if group_name=='panel' else 'Blind-')+name
        if replay and group_name!='panel':
            tag=replacements.get(name,tag)
        runs=only(rows,session=tag)
        if not runs:
            continue
        d=only(runs,phase='diag')
        a,b=(one(d,label=k) for k in ('A','Rule'))
        c=b['screening']
        verdict={k:probe[k] for k in ('system','group','S_FE','free_k2','min_g2')}
        verdict['session']=tag
        same=[]
        for x in only(runs,label='A'):
            y=one(runs,label='Rule',phase=x['phase'])
            if x['history']!=y['history'] or x['start']!=y['start']:
                raise ValueError('unmatched mixing controls')
            if y['screening']['selected']!=c['selected']:
                raise ValueError(f'{tag}: inconsistent gate selection')
            traj=lambda j:[(t['NormRD'],t['Uele']) for t in steps[tag,j['job']]]
            same.append(traj(x)==traj(y))
        verdict.update(selected=c['selected'],thermal=float(c['thermal']),
                       thermal_ratio=float(c['thermal'])/float(c['free_k2']),
                       first_k2=c['first_k2'],identical_all=all(same),
                       change=residual_change(a['N6'],b['N6']))
        for tr in d:
            k=tr['label']
            sample=only(runs,label=k,timed=True)
            trials=only(runs,label=k,standard=True)
            verdict[k]=tr['N6']
            verdict[k+'_standard_N6']=distinct(trials,'N6')
            verdict[k+'_r']=center(sample,'r')
            verdict[k+'_s']=center(sample,'wall_s')
            verdict[k+'_ok']=all(j['accepted'] for j in trials)
            if k=='V7':
                # A lock by timeout has no "selected" event, but still
                # applies the ordinary path. Report what the solver used.
                paths=[event['path']['applied'] for event in steps[tag,tr['job']]
                       if 'path' in event]
                verdict['path']=paths[-1] if paths else None
                verdict['autopath_reason']=tr.get('autopath_reason')
                verdict['path_updates']=tr.get('autopath_updates')
                verdict['path_votes']=tr.get('votes')
        findings.append(verdict)
    write_csv(root/('prospective'+suffix+'.csv'),findings)
    tests={}
    for group_name,groups in [('all',['metal','variant']),('new',['metal']),('panel',['panel'])]:
        selected=[v for v in findings if v['group'] in groups]
        signs=sign_test([r['change'] for r in selected])
        signs['exceed']=[r['system'] for r in selected if r['change'] is not None and r['change']>2]
        signs['ineligible']=[r['system'] for r in selected if not r['A_ok'] or not r['Rule_ok']]
        signs['missing_inputs']=[r['system'] for r in selected if r['change'] is None]
        signs['all_inputs']=len(selected)==sum(r['group'] in groups for r in registrations(root))
        signs['decision']=('reject' if signs['exceed'] else
                           'hold' if not signs['all_inputs'] or signs['missing'] or signs['ineligible']
                           or signs['p'] is None or signs['p']>=.05 or signs['fewer']<=signs['more']
                           else 'support')
        tests[group_name]=signs
    dump(root/('signs'+suffix+'.json'),tests)


def spin_component(label, index, event):
    """Reconcile the weighted spin decomposition with the 12-decimal SCF log."""
    part = event['spin_norm']
    total = float(part['total'])
    charge = float(part['charge'])
    magnetic = float(part['magnetic'])
    if (int(part['spin_norm']) != index or
            any(x<0 or not math.isfinite(x) for x in (total,charge,magnetic)) or
            not math.isclose(total,float(event['NormRD']),abs_tol=5.1e-13,rel_tol=0) or
            not math.isclose(math.hypot(charge,magnetic),total,rel_tol=1e-8,abs_tol=1e-16)):
        raise ValueError(f'{label} SCF {index}: inconsistent spin residual')
    return dict(label=label,step=index,norm=event['NormRD'],total=total,charge=charge,
                magnetic=magnetic,magnetic_fraction_sq=(magnetic/total)**2 if total else None)


def iron(root,rows,steps):
    runs=only(rows,system=FE,**{'class':'Iron'})
    if not runs:
        return
    target=load(root/'iron-target.json')
    summary=[]
    for run in runs:
        spin_error=math.dist(run['total_spin'],target['total_spin'])
        local_error=max(math.dist(a,b) for a,b in zip(run['spins'],target['spins']))
        summary.append(dict(session=run['session'],job=run['job'],label=run['label'],
                            total=run['total_spin'][2],spin_error=spin_error,site_error=local_error,
                            target=run['target_spin'],converged=run['converged'],
                            success=run['target_spin'] and run['converged'],accepted=run['accepted'],
                            **{k:run[k] for k in ('steps','last_residual','N5','N6','N8','r','wall_s')}))
    write_csv(root/'iron.csv',summary)
    spins, components = [], []
    for probe in only(runs,phase='diag'):
        seq = steps[probe['session'],probe['job']]
        norms = [spin_component(probe['label'],i,event) for i,event in enumerate(seq,1)
                 if 'spin_norm' in event]
        if [s['step'] for s in norms] != list(range(probe['start'],probe['steps']+1)):
            raise ValueError(f"{probe['job']}: missing spin decomposition")
        spins.extend(norms)
        pulay = [t['pulay'] for t in seq if 'pulay' in t]
        entry = dict(label=probe['label'],pulay=len(pulay),
                     screened=sum(float(p['screen2'])>0 for p in pulay),
                     split=sum(float(p['alpha'])!=float(p['alpha_m']) for p in pulay))
        for start,end in ((5,20),(21,40),(41,60)):
            band = [s for s in norms if start<=s['step']<=end]
            prefix = f'steps_{start}_{end}_'
            entry[prefix+'samples'] = len(band)
            for k in ('charge','magnetic','magnetic_fraction_sq'):
                entry[prefix+'median_'+k] = center(band,k)
        components.append(entry)
    write_csv(root/'iron-norms.csv',spins)
    write_csv(root/'iron-components.csv',components)
    tests={}
    for label in ('NS','K2S'):
        changes=[]
        for (tag,),samples in group(only(runs,timed=True),'session').items():
            x,y=(one(samples,label=k) for k in ('A1',label))
            # Negative changes denote more successes for the candidate.
            changes.append(int(x['converged'] and x['target_spin'])-int(y['converged'] and y['target_spin']))
        if len(changes)==3:
            sign=sign_test(changes)
            tests[label]=dict(candidate_only=sign['fewer'],baseline_only=sign['more'],
                              same=sign['tied'],p=1. if sign['p'] is None else sign['p'])
    dump(root/'mcnemar.json',tests)


def confirmation_pairs(rows, steps):
    """Match within the exploratory startup, independently of the FP64 reference."""
    for (session,phase), trials in group(only(rows,**{'class':'Short'}),'session','phase').items():
        base = one(trials,label='NS')
        for label in ('Guard','H2'):
            test = one(trials,label=label)
            if not test['F']:
                raise ValueError(f'{session}/{phase}-{label}: missing FP64 confirmation')
            if test['F']==1 and test['converged'] and test.get('permit_first')!=1:
                raise ValueError(f'{session}/{phase}-{label}: unauthorized early stop')
            delta = differences(test,base)
            first = steps[session,test['job']][test['M']]
            yield dict(session=session,phase=phase,label=label,timed=test['timed'],
                       baseline_M=base['M'],baseline_F=base['F'],M=test['M'],F=test['F'],
                       permit_first=test.get('permit_first'),first_fp64_norm=first['NormRD'],
                       first_fp64_dUele=first['dUele'],last_residual=test['last_residual'],
                       delta_s=test['wall_s']-base['wall_s'],
                       delta_energy_per_atom=delta['energy_per_atom'],delta_force=delta['force'],
                       delta_chemical_potential=delta['potential'],delta_stress=delta['stress'],
                       delta_electrons=delta['electrons'],accepted=base['accepted'] and test['accepted'],
                       within_limit=all(d is None or d<=LIMIT[k] for k,d in delta.items()))


def performance(root,rows,meta,steps):
    extra={}
    for tag,left,right,n in [('Overhead','A','NS',4),('Mixed','NS','K0S',4)]:
        probes=[r for r in rows if r['class']==tag and (tag!='Mixed' or r['system']==AL)]
        pairs=paired(probes,meta,(left,right))
        if len(pairs)!=n:
            continue
        result=timing(pairs)
        x=[a['mixing_s']/a['steps'] for a,b in pairs]
        y=[b['mixing_s']/b['steps'] for a,b in pairs]
        result.update(base=left,candidate=right,baseline_mix=mean(x),candidate_mix=mean(y),
                      mix_change_percent=100*(mean(y)/mean(x)-1),steps=[[a['steps'],b['steps']] for a,b in pairs],
                      all_accurate=all(r['accepted'] for r in probes if r['standard'] and r['label'] in (left,right)))
        if tag=='Overhead':
            # Use the startup pairs directly. Do not treat individual SCF
            # iterations as independent observations of the extra work.
            change = [b-a for a,b in zip(x,y)]
            excess = [b-1.01*a for a,b in zip(x,y)]
            result.update(mix_delta_s_per_step=mean(change),
                          mix_delta_ci_s_per_step=interval(change)[0],
                          above_one_percent_ci_s_per_step=interval(excess)[0])
        extra[tag]=result
    dump(root/'supplement.json',extra)
    checks=[]
    for row in rows:
        if row['phase']!='diag' or row['precision']!='Mixed':
            continue
        seq=steps[row['session'],row['job']]
        norms=[float(e['NormRD']) for e in seq]
        before=norms[:row['M']]
        checks.append(dict(session=row['session'],label=row['label'],steps=row['steps'],
                           M=row['M'],F=row['F'],minimum_before=min(before,default=None),
                           last_before=before[-1] if before else None,
                           hit_before=any(x<=1.e-8 for x in before),last_residual=row['last_residual']))
    write_csv(root/'before-confirmation.csv',checks)
    if any(row['class']=='Short' for row in rows):
        write_csv(root/'confirmation-pairs.csv',confirmation_pairs(rows,steps))


def responses(root, rows, steps):
    """Retain all band fits, including estimates unsafe to reuse as a strength."""
    from diagnose_scf_v7 import secants, summaries as band_summaries
    samples=[]
    results=[]
    k2={}
    for probe in only(rows, phase='trace', **{'class':'Trace'}):
        tag,job=probe['session'],probe['job']
        seq=steps[tag,job]
        values=[float(item['step']['nu_T']) for item in seq
                if 'nu_T' in item.get('step',{})]
        thermal=4*math.pi*median(values) if values else None
        bands=[dict(session=tag,job=job,accepted=probe['accepted'],**r) for r in secants(seq)]
        samples.extend(bands)
        for info in band_summaries(bands):
            info.update(system=probe['system'],thermal_k2=thermal)
            prior=info['prior']
            if info['band']=='long' and thermal and prior is not None and prior>1:
                estimate=thermal*(info['fit']-1)/(prior-1)
                info.update(estimate=estimate)
                if estimate>0 and math.isfinite(estimate):
                    k2[probe['system']]=estimate
            results.append(info)
    if results:
        write_csv(root/'response-bands.csv',results)
        write_csv(root/'response-steps.csv',samples)
    if (root/'choice.json').exists() and load(root/'choice.json')['selected']=='secant':
        needed={r['system'] for r in registrations(root)}
        if needed<=k2.keys():
            from plan_scf_v10 import freeze
            freeze(root/'prospective-secants.json',{s:k2[s] for s in sorted(needed)})


def dna_contrasts(pairs):
    """Display the timing decomposition separately from the primary wall time."""
    for a,b in pairs:
        delta = b['wall_s']-a['wall_s']
        mix = b['mixing_s']-a['mixing_s']
        diag = b['diagonalization_s']-a['diagonalization_s']
        yield dict(session=a['session'],first_arm=min((a,b),key=lambda r:r['index'])['label'],
                   standard_s=a['wall_s'],candidate_s=b['wall_s'],delta_s=delta,
                   mixing_delta_s=mix,diag_delta_s=diag,
                   outside_diag_delta_s=delta-diag,outside_both_delta_s=delta-diag-mix,
                   residual_A=a['last_residual'],residual_other=b['last_residual'],
                   steps_A=a['steps'],steps_other=b['steps'],votes=b.get('votes'),
                   selected_step=b.get('selected_step'),accepted=a['accepted'] and b['accepted'])


def analyse_dna(root,rows,meta):
    from scipy.stats import t
    data=[]
    results={}
    for name,label in [('RuleDNA','Rule'),('CheckDNA','V7'),('PilotDNA','V7'),('ConfirmDNA','V7')]:
        group_rows=[r for r in rows if r['class']==name]
        series=paired(group_rows,meta,('A',label))
        if not series:
            continue
        summary=timing(series)
        contrasts=list(dna_contrasts(series))
        data.extend(contrasts)
        summary.update(accepted=all(r['accepted'] for r in group_rows),
                       warnings=sum(r['workspace_warnings'] for r in group_rows),
                       candidate_first=sum(d['first_arm']==label for d in contrasts))
        for segment,key in [('mixing_s','mixing'),('diagonalization_s','diag'),
                            ('outside_diag_s','outside_diag'),('outside_both_s','outside_both')]:
            d=values(contrasts,key+'_delta_s')
            summary[segment]=mean(d)
            summary[segment+'_sd']=stdev(d) if len(d)>1 else None
        n=len(series)
        if name=='PilotDNA' and n==4:
            design=power_design(values(contrasts,'delta_s'),summary['baseline_s'],dna=True)
            path=root/'pilot-DNA.json'
            if path.is_file():
                recorded=load(path)
                if any(not math.isclose(recorded[k],v,rel_tol=1.e-12) if isinstance(v,float)
                       else recorded[k]!=v for k,v in design.items()):
                    raise ValueError('DNA design differs from the measured pilot')
            summary.update(planned=design['planned'],sd_fraction=design['sd_fraction'],
                           hold=design['hold'] or bool(summary['warnings']) or not summary['accepted'])
        if n>=2:
            upper=summary['mean_delta_s']+float(t.isf(.025/2,n-1))*summary['sd_s']/n**.5
            margin=summary['baseline_s']*.005
            summary.update(upper_s=upper,margin_s=margin,
                           mixing_below_50ms=abs(summary['mixing_s'])<.05)
            if name=='ConfirmDNA':
                expected=load(root/'pilot-DNA.json')['planned']
                summary['passed']=bool(n==expected and upper<margin and summary['accepted']
                                       and not summary['warnings'])
        results[name]=summary
    if results:
        write_csv(root/'dna-pairs.csv',data)
        (root/'dna.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


def analyse(root,v7=None):
    rows,steps,meta=session_data(root)
    refs=references(root,rows,meta,v7)
    write_csv(root/'jobs.csv',map(compact,rows))
    write_csv(root/'summary.csv',summaries(rows))
    write_csv(root/'repeatability.csv',repeatability(rows))
    write_csv(root/'accuracy.csv',accuracy(rows))
    reference_rows=[]
    for row in rows:
        if row['phase']=='ref' or (row['class']=='Native' and row['label']=='H7' and row['timed']):
            reference_rows.append(compact(row))
    write_csv(root/'references.csv',reference_rows)
    independent(root,rows,meta,steps)
    sweep(root,rows)
    prospective(root,rows,steps)
    prospective(root,rows,steps,replay=True)
    iron(root,rows,steps)
    performance(root,rows,meta,steps)
    responses(root,rows,steps)
    analyse_dna(root,rows,meta)
    progress=[]
    for (key,), jobs in group(rows,'class').items():
        standard=only(jobs,standard=True)
        progress.append(dict(series=key,total=len(jobs),systems=len(set(values(jobs,'system'))),
                             starts=len(set(values(jobs,'session'))),standard=len(standard),
                             warm=len(only(jobs,phase='warm')),timed=len(only(jobs,timed=True)),
                             diag=len(only(jobs,phase='diag')),converged=sum(values(standard,'converged')),
                             path=sum(values(standard,'scope')),unverified=sum(r['ref'] is None for r in standard),
                             scf_ok=sum(values(standard,'scf_ok')),
                             accepted=sum(values(standard,'accepted')),wall_h=sum(values(jobs,'wall_s'))/3600))
    write_csv(root/'counts.csv',progress)
    missing=sorted(set(values(rows,'system'))-set(refs))
    print(f'{len(rows)} SCFs, {len(meta)} startups, {len(refs)} reference systems. Missing:', *missing)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--v7',type=Path)
    args=parser.parse_args()
    analyse(args.root,args.v7)
