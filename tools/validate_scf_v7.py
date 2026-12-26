#!/usr/bin/env python3
"""Power and independent-startup comparisons for predeclared SCF experiments.

Uses SciPy only for inference. A startup, however many randomized rounds it
contains, contributes exactly one mean difference. Do not re-use pilot data.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as st

from report_scf_v7 import grouped, jobs


def sample_size(sd, gap, alpha=.05, power=.80):
    """Two-sided paired t, under a normal mean shift of gap in units of sd."""
    from numpy import errstate
    from scipy.stats import t, nct
    if not (sd>=0 and gap>0 and 0<alpha<1 and 0<power<1):
        raise ValueError('invalid power calculation')
    if not sd:
        return None
    def enough(n):
        v=n-1
        c=t.isf(alpha/2,v)
        shift=math.sqrt(n)*gap/sd
        with errstate(divide='ignore'):
            probability=nct.sf(c,v,shift)+nct.cdf(-c,v,shift)
        if not math.isfinite(probability):
            raise ValueError('undefined noncentral t probability')
        return probability>=power
    low, high=1,2
    while not enough(high):
        high*=2
        if high>10**9:
            return None
    while low+1<high:
        mid=(low+high)//2
        if enough(mid):
            high=mid
        else:
            low=mid
    return high


def holm(p):
    out=[1.]*len(p)
    previous=0.
    for i,j in enumerate(sorted(range(len(p)),key=p.__getitem__)):
        previous=min(1.,max(previous,(len(p)-i)*p[j]))
        out[j]=previous
    return out


def interval(values):
    from scipy.stats import t
    n=len(values)
    if n<2:
        return None, None
    mean=st.mean(values)
    se=st.stdev(values)/math.sqrt(n)
    if not se:
        return None,None
    half=t.isf(.025,n-1)*se
    return [mean-half,mean+half],float(2*t.sf(abs(mean)/se,n-1))


def paired(root, name, control, candidate, mode):
    directory=root/name
    meta=json.loads((directory/'metadata.json').read_text())
    if meta.get('compare_baseline'):
        raise ValueError('separate cross-build controls are not part of the validation family')
    if meta.get('trace') or meta.get('profile') or meta.get('verify_update') or meta['warmup']<1:
        raise ValueError('only uninstrumented post-warmup trials are eligible')
    rows=list(jobs(directory))
    if 'shared_fp64' not in meta and (rows[0]['phase']!='reference' or not rows[0]['accepted']):
        raise ValueError('invalid FP64 reference')
    measured=[r for r in rows if r['phase']=='timed']
    pairs=[]
    for group in grouped(measured,'round').values():
        by_label={r['label']:r for r in group}
        if len(by_label)!=len(group):
            raise ValueError('duplicate label in one randomized round')
        a,b=by_label[control],by_label[candidate]
        if a.get('out_of_scope') or b.get('out_of_scope'):
            raise ValueError('wrong execution path')
        pairs.append((a,b))
    if not pairs or len(pairs)!=meta['repeats']:
        raise ValueError('incomplete pairing')
    def duration(r):
        value=r.get('wall_s') or r.get('failed_elapsed_s')
        if not value or not 0<value<math.inf:
            raise ValueError('invalid elapsed time')
        return value
    x=[duration(a) for a,b in pairs]
    y=[duration(b) for a,b in pairs]
    settings={k:meta[k] for k in ('candidate','candidate_libraries','sha256','ranks','threads','settings','limits',
                                    'case_environment','cases','warmup','repeats')}
    settings['env']={k:v for k,v in meta['environment'].items() if not k.startswith('CUDA_MPS_')}
    settings['specs']=meta['input_overrides']
    for key in ('shared_fp64','materials','launcher'):
        if key in meta:
            settings[key]=meta[key]
    settings['executed']={r['label']:r['input_sha256'] for r in rows if r.get('input_sha256')}
    result=dict(session=name, n=len(pairs), control_s=x,candidate_s=y,
                accepted=sum(a['accepted'] and b['accepted'] for a,b in pairs),
                control_ok=sum(a['accepted'] for a,b in pairs),candidate_ok=sum(b['accepted'] for a,b in pairs),
                control_steps=[a.get('steps') for a,b in pairs],candidate_steps=[b.get('steps') for a,b in pairs],
                paths=[b.get('last_path') for a,b in pairs],
                delayed=sum(j>=1.3*i for i,j in zip(x,y)),
                peak_MiB=max((r.get('peak_device_MiB') or 0) for pair in pairs for r in pair))
    if mode=='noninferiority' and any(path!='A' or b.get('pulay') or not b.get('selected_step') or
                                     b.get('disagreements') for (a,b),path in zip(pairs,result['paths'])):
        result['not_locked_A']=True
    return meta['environment']['CUDA_MPS_PIPE_DIRECTORY'],settings,result


def compare(root, spec, family, pilot, used):
    from scipy.stats import chi2
    if spec['goal'] not in ('speed','noninferiority'):
        raise ValueError('unknown endpoint')
    sessions=[]
    signature=None
    instances=set()
    names=spec['pilot' if pilot else 'validation']
    if not pilot and set(names)&set(spec['pilot']):
        raise ValueError('pilot and validation overlap')
    for name in names:
        session,config,values=paired(root,name,spec['control'],spec['candidate'],spec['goal'])
        if 'seeds' in spec:
            meta=json.loads((root/name/'metadata.json').read_text())
            if (spec['seeds'][name]!=meta['seed'] or meta['cases']!=[spec['control'],spec['candidate']]
                    or meta['first_round_extra'] or meta['repeats']!=1 or meta['warmup']!=1):
                raise ValueError('unexpected randomized block')
        if not session or session in instances or (session in used and used[session]!=name):
            raise ValueError('duplicate or missing MPS identifier')
        instances.add(session)
        used[session]=name
        if signature and config!=signature:
            raise ValueError('inconsistent experimental conditions')
        signature=config
        sessions.append(values)
    n=len(sessions)
    if n<2:
        raise ValueError('need at least two independent startups')
    a=[st.mean(x['control_s']) for x in sessions]
    b=[st.mean(x['candidate_s']) for x in sessions]
    delta=[y-x for x,y in zip(a,b)]
    tested=[y-1.005*x for x,y in zip(a,b)] if spec['goal']=='noninferiority' else delta
    sd=st.stdev(tested)/st.mean(a)
    base_sd=st.stdev(delta)/st.mean(a)
    # A one-sided 80% upper bound on SD and a Bonferroni design allowance.
    inflated=sd*math.sqrt((n-1)/chi2.ppf(.20,n-1))
    valid=all(r['accepted']==r['n'] and not r.get('not_locked_A') for r in sessions)
    times=[v for r in sessions for v in r['candidate_s']]
    controls=[v for r in sessions for v in r['control_s']]
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    out=dict(name=spec['name'],goal=spec['goal'],startups=n,valid=valid,sessions=sessions,
             configuration=key,control_median_s=st.median(controls),control_max_s=max(controls),
             accepted_pairs=sum(r['accepted'] for r in sessions),pairs=sum(r['n'] for r in sessions),
             candidate_median_s=st.median(times),candidate_max_s=max(times),
             delayed=sum(r['delayed'] for r in sessions),peak_MiB=max(r['peak_MiB'] for r in sessions),
             control_s=st.mean(a),candidate_s=st.mean(b),delta_s=st.mean(delta),
             delta_percent=100*st.mean(delta)/st.mean(a),test_mean_s=st.mean(tested),
             relative_sd=base_sd,test_relative_sd=sd)
    if pilot:
        out.update(n_half=sample_size(base_sd,.005),n_one=sample_size(base_sd,.01),
                   n_design=sample_size(sd,.005 if spec['goal']=='noninferiority' else spec['effect']),
                   n_with_allowance=sample_size(inflated,.005 if spec['goal']=='noninferiority'
                                                else spec['effect'],.05/family))
    else:
        out['delta_ci'],_=interval(delta)
        out['test_ci'],out['p']=interval(tested)
        out['planned']=spec['required']
        out['complete']=n>=spec['required']
    return out


def validate(root, specification, pilot):
    specs=json.loads(specification.read_text())
    if not specs or len({s['name'] for s in specs})!=len(specs):
        raise ValueError('a nonempty family of distinct comparisons is required')
    used={}
    # A pair of endpoints can share the same randomized block. Pilots
    # cannot appear in any member of the validation family, even by alias.
    plan=[compare(root,s,len(specs),True,used) for s in specs]
    if pilot:
        return plan
    used=dict.fromkeys(used,'pilot')
    results=[compare(root,s,len(specs),False,used) for s in specs]
    for row,design in zip(results,plan):
        if row['configuration']!=design['configuration']:
            raise ValueError('different experimental conditions from pilot')
        needed=design['n_with_allowance']
        if not needed or row['planned']<needed:
            raise ValueError('unsupported validation size')
        row['valid']=row['valid'] and design['valid']
    p=holm([r['p'] if r['valid'] and r['complete'] and r['p'] is not None else 1 for r in results])
    for row,adj in zip(results,p):
        row['p_holm']=adj
        row['pass']=bool(row['valid'] and row['complete'] and adj<.05 and
                         row['test_ci'] and row['test_ci'][1]<0)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions',type=Path)
    parser.add_argument('spec',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    print(json.dumps(validate(args.sessions,args.spec,args.pilot),indent=2,allow_nan=False))
