#!/usr/bin/env python3
"""Screen AutoPath thresholds on the shared prefix, never on a selected path.

An optimistic fixed-path comparison. A delayed start/retirement changes
the orbit. Check the chosen rule on the actual binary before validation.
"""
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
import statistics

from report_scf_v7 import grouped, jobs, unpack, write_csv


def midpoints(values):
    ordered=sorted(set(values))
    for a,b in zip(ordered,ordered[1:]):
        mid=math.sqrt(a*b) if a>0 and b/a>=10 else (a+b)/2
        if a<mid<b:
            yield mid


def choose(samples, s1, s2, single=False, screening=True):
    """Simulate only the initial window. Never follow a counterfactual suffix."""
    previous=last=None
    count=0
    for i,x in enumerate(samples,1):
        dn=x['derivative'] if x['valid'] and 0<=x['B']<=1 else 0
        valid=dn>0 and previous and .8<=dn/previous<=1.25 and 0<=x['rho']<=1.4
        previous=dn
        if valid:
            route='A' if x['S']<s1 else 'K0' if x['S']<s2 or not screening else 'K0S'
            if single or route==last:
                return route,i
            last=route
        else:
            last=None
        count=i
        if i==4:
            break
    return 'A',count


def window(events, start):
    result=[]
    for i,step in enumerate(events,1):
        x=step.get('autopath')
        if not x:
            continue
        if not result and (float(x['B'])>1 or int(step['pulay']['rows'])<2):
            continue
        if int(x['mode']) or float(x['screen2']) or float(x['alpha'])!=float(x['alpha0']):
            raise ValueError('use a diagnostic-only ordinary-width trajectory')
        history=i if i<=6 else i-(start-3)
        if int(step['pulay']['history'])!=history or (result and result[-1]['step']+1!=i):
            raise ValueError('nonconsecutive prefix')
        result.append(dict(step=i,history=int(step['pulay']['history']),**{
            k:float(x[k]) for k in ('B','S','rho','valid','derivative','d2t','omitted')}))
        if len(result)==4:
            return result
    raise ValueError('incomplete decision window')


def material(name):
    return re.match(r'[a-zA-Z]+', name).group()


def regret(rows):
    base=rows['A']
    # A small full-spectrum cell uses four products whatever the request.
    # This is an eligible mixer contrast, never a 5-vs-7 observation.
    ok={k:r for k,r in rows.items() if all(x['accepted'] and x['band_diisk'] for x in r)}
    if not ok:
        return dict.fromkeys(rows)
    best=min(ok,key=lambda k:statistics.mean(x['wall_s'] for x in ok[k]))
    fastest=ok[best]
    scale=statistics.mean(x['wall_s'] for x in fastest)
    costs={k:None for k in rows}
    for k,batch in ok.items():
        if [r['round'] for r in batch]!=[r['round'] for r in fastest] or len(batch)!=len(base):
            raise ValueError('unpaired comparison')
        d=[a['wall_s']-b['wall_s'] for a,b in zip(batch,fastest)]
        # Descriptive resolution within this screening startup only.
        noise=2*statistics.stdev(d)/math.sqrt(len(d)) if len(d)>1 else 0
        costs[k]=max(0,statistics.mean(d))/scale if statistics.mean(d)>noise else 0
    return costs


def inputs(path,diagnostics):
    out={}
    for d in sorted(path.glob('E4-*')):
        meta=json.loads((d/'metadata.json').read_text())
        name=Path(meta['input']).stem
        batch=grouped((r for r in jobs(d) if r['phase']=='timed'),'label')
        if not {'A7','K0','K0S'}<=batch.keys():
            raise ValueError('missing fixed paths')
        measured={k:batch[v] for k,v in [('A','A7'),('K0','K0'),('K0S','K0S')]}
        diagnostic=path/(diagnostics+'-'+name)
        lookup=json.loads((diagnostic/'metadata.json').read_text())
        if any(meta[k]!=lookup[k] for k in ('sha256','ranks','threads')):
            raise ValueError(f'{name}: changed probe or parallel layout')
        events=unpack(diagnostic/'steps.json.gz')
        trace=events.get('000-A5') or events.get('000-A5T')
        prefix=window(trace,int(measured['A'][0]['start']))
        out[name]=dict(prefix=prefix,regret=regret(measured),
                       mean_s={k:statistics.mean(r['wall_s'] for r in rows) for k,rows in measured.items()},
                       accepted={k:sum(r['accepted'] for r in rows) for k,rows in measured.items()})
    return out


def evaluate(data, settings, single=False):
    s1,s2=settings
    routes={k:choose(v['prefix'],s1,s2,single)[0] for k,v in data.items()}
    costs={k:data[k]['regret'][p] for k,p in routes.items()}
    return score(costs, routes, s1, s2)


def score(costs, routes, s1=None, s2=None):
    finite=[v for v in costs.values() if v is not None]
    return dict(s1=s1,s2=s2,failures=len(routes)-len(finite),worst=max(finite,default=None),
                mean=statistics.mean(finite) if finite else None,**routes)


def candidates(data):
    values=[x['S'] for d in data.values() for x in d['prefix'] if x['valid']]
    unique={}
    for settings in combinations(midpoints(values),2):
        result=evaluate(data,settings)
        key=tuple(result[k] for k in data)
        # Within a prediction-equivalent class avoid choosing a boundary
        # on roundoff-scale fluctuations of one nearly stationary cell.
        lo,hi=settings
        margin=min(lo,1-hi,(hi-lo)/2,min(abs(s-v) for s in settings for v in values))
        result['margin']=margin
        if key not in unique or margin>unique[key]['margin']:
            unique[key]=result
    return sorted(unique.values(),key=lambda r:(r['failures'],r['worst'],r['mean'],-r['margin']))


def calibrate(path,output,diagnostics):
    output.mkdir(parents=True,exist_ok=True)
    data=inputs(path,diagnostics)
    if not data:
        raise ValueError('no E4 controls')
    training=json.dumps(data,allow_nan=False,indent=2)+'\n'
    rows=candidates(data)
    if not rows:
        raise ValueError('no thresholds can be identified')
    # Reproducing the same fit is allowed. A changed fit needs its own folder.
    choice=dict(training_sha256=hashlib.sha256(training.encode()).hexdigest(),
                selection=rows[0],single_vote=evaluate(data,(rows[0]['s1'],rows[0]['s2']),True),
                status='experimental')
    saved=json.dumps(choice,allow_nan=False,indent=2)+'\n'
    dest=output/'choice.json'
    if dest.exists() and dest.read_text()!=saved:
        raise ValueError('refusing to replace a frozen candidate')
    (output/'training.json').write_text(training)
    dest.write_text(saved)
    fixed=[score({k:x['regret'][p] for k,x in data.items()},dict.fromkeys(data,p))
           for p in ('A','K0','K0S')]
    write_csv(output/'candidates.csv',rows+fixed)
    folds=[]
    for family in sorted({material(k) for k in data}):
        train={k:d for k,d in data.items() if material(k)!=family}
        test={k:d for k,d in data.items() if material(k)==family}
        fitted=candidates(train)
        if not fitted:
            folds.append(dict(held_out=family,status='unidentified'))
            continue
        best=fitted[0]
        folds.append(dict(held_out=family,status='screened',**evaluate(test,(best['s1'],best['s2']))))
    write_csv(output/'folds.csv',folds)
    print(len(rows),'distinct path assignments')
    print(rows[0])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--diagnostics',default='Thermal')
    args=parser.parse_args()
    calibrate(args.sessions,args.output,args.diagnostics)
