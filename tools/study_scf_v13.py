"""Prospective sample sizes, independent comparisons and historical replay for v13."""
from datetime import datetime, timedelta, timezone
import json
import math
from statistics import mean, stdev

from benchmark_adaptive_scf import digest
from report_scf_v7 import unpack, write_csv
from report_scf_v10 import manifest, one
from validate_scf_v7 import sample_size


def functional_windows(work):
    """Active intervals for FePt on the separate set of physical cores.

    Explicit signals are sent only to this study's own MPI ranks. The
    driver's waiting time is never used as a performance observation.
    """
    path=work/'nc-pauses'
    changes=path.read_text().splitlines() if path.exists() else []
    for meta in sorted((work/'nc').glob('FePt-*/metadata.json')):
        data=json.loads(meta.read_text())
        tag=data['tag']
        start=data['started']
        events=[s.split() for s in changes if s.split()[1]==tag]
        for stamp,_,op,*ids in events:
            if op.startswith('driver_'):
                continue
            if len(set(ids))!=data['ranks'] or op not in ('STOP','CONT'):
                raise ValueError('incomplete functional job event')
            t=datetime.fromisoformat(stamp.replace(',','.')).timestamp()
            if op=='STOP' and start is not None and t>start:
                yield tag,start,t
                start=None
            elif op=='CONT' and start is None:
                start=t
            else:
                raise ValueError('nonalternating functional control events')
        if start is not None:
            result=meta.parent/'result.json'
            end=json.loads(result.read_text())['ended'] if result.exists() else math.inf
            yield tag,start,end


def job_overlap(work,root):
    """Record input creation and the exterior bound on each CPU MPI job.

    Use the next input or the final results write as a conservative upper
    bound. Wall times for comparisons always come from the monotonic clock.
    """
    windows=list(functional_windows(work))
    logs=[]
    def timestamp(t):
        return datetime.fromtimestamp(t,timezone(timedelta(hours=9))).isoformat(timespec='milliseconds')
    for record in sorted((root/'sessions').glob('*.json.gz')):
        tag=record.name.split('.')[0]
        if not tag.startswith(('Cpu-', 'Small-')):
            continue
        folder=work/'runs'/tag
        jobs=json.loads((folder/'runs.json').read_text())
        names=[r['phase']+'-'+r['label'] for r in jobs]
        times=[(folder/key/'input.dat').stat().st_mtime for key in names]
        times.append((folder/'runs.json').stat().st_mtime)
        for i,key in enumerate(names):
            start,end=times[i:i+2]
            if start>end or end-start+.1<jobs[i]['wall_s']:
                raise ValueError('wall clock record does not cover MPI invocation')
            overlap={}
            for item,l,r in windows:
                duration=min(end,r)-max(start,l)
                if duration>0:
                    overlap[item]=overlap.get(item,0)+duration
            logs.append(dict(session=tag,job=key,begin=timestamp(start),end_bound=timestamp(end),
                             measured=jobs[i]['phase'] in ('t1','t2'),functional=' '.join(overlap),
                             overlap_upper_s=round(sum(overlap.values()),3)))
    if logs:
        write_csv(root/'cpu-windows.csv',logs)
        if any(r['measured'] and r['functional'] for r in logs):
            raise ValueError('functional NC work overlaps CPU timing')


def prestage_replay(root, v10):
    """Page 23. Printed records only. No orbital or restart files are synthesized."""
    inputs=manifest(root/'launch/prestage-replay.sha256')
    if len(inputs)!=3:
        raise ValueError('expected three historical launches')
    data=[]
    for name,sha in inputs.items():
        if digest(v10/name)!=sha:
            raise ValueError('pre-stage series changed')
        archive=unpack(v10/name)
        for mode in ('A2','NS','K0S','K2RS','K2S'):
            key='t1-'+mode
            row=one(archive['rows'],job=key)
            history=archive['timelines'][key]
            if not row['converged'] or len(history)!=row['steps']:
                raise ValueError('incomplete pre-stage')
            for k in (4,6,8,10):
                eps=10.**(-k)
                j=next((i for i in range(1,len(history))
                        if abs(float(history[i]['dUele']))<eps and
                        float(history[i-1]['NormRD'])**2<10*eps),None)
                if j is None or (k==10 and j+1!=row['steps']):
                    raise ValueError('inconsistent printed-series stop')
                data.append(dict(source=name,label=mode,criterion=eps,first=j+1,
                                 previous_residual=float(history[j-1]['NormRD']),
                                 band_delta=float(history[j]['dUele']),actual_stop=row['steps']))
    write_csv(root/'nc'/'prestage-v10.csv',data)


def plan_pairs(kind, pairs, *, fallback=False):
    """Each pair is (control time, alternative time) from one new launch.

    This function does not decide on quality of the input. Check the reference,
    actual route, independent order, magnetic state and convergence first.
    """
    from scipy.stats import chi2
    gap,alpha={'DNA':(.004,.025),'NC':(.05,.05),'mixed':(.03,.025)}[kind]
    if len(pairs)!=4 or any(not (math.isfinite(t) and t>0) for pair in pairs for t in pair):
        raise ValueError('four independent complete positive timings required')
    a=mean(x for x,y in pairs)
    changes=[y-x for x,y in pairs]
    sd=stdev(changes)
    upper=sd/a*math.sqrt(3/chi2.ppf(.2,3))
    estimate=sample_size(upper,gap,alpha,.80)
    held=fallback or estimate is None or (sd/a>.0025 if kind=='DNA' else estimate>24)
    planned=None if held else max(2 if kind=='DNA' else 6,estimate+estimate%2)
    return dict(kind=kind,differences_s=changes,baseline_s=a,sd_s=sd,sd_fraction=sd/a,
                upper_fraction=upper,alpha=alpha,gap=gap,raw=estimate,planned=planned,
                hold=held,fallback=fallback)


def confidence(differences, alpha):
    from scipy.stats import t
    n=len(differences)
    if n<2 or not 0<alpha<1 or not all(map(math.isfinite,differences)):
        raise ValueError('invalid independent contrast')
    center=mean(differences)
    se=stdev(differences)/math.sqrt(n)
    width=float(t.isf(alpha/2,n-1))*se
    return dict(low_s=center-width,high_s=center+width,delta_s=center,
                p=float(2*t.sf(abs(center)/se,n-1)) if se else None)
