#!/usr/bin/env python3
"""Compare complete SCF runs using paired differences and MPS-session blocks."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import random
import statistics

from benchmark_adaptive_scf import LIMIT, differences


def load_runs(directory):
    path = directory/'runs.json'
    if path.is_file():
        return json.loads(path.read_text())
    with gzip.open(directory/'runs.json.gz', 'rt') as f:
        return json.load(f)


def read_sessions(directories):
    """Validate pairing before pooling. Never silently drop missing/failed rows."""
    rows = []
    layout = None
    anchor = None
    sessions = {}
    for directory in directories:
        meta = json.loads((directory/'metadata.json').read_text())
        if meta.get('trace') or meta.get('profile') or meta.get('verify_update') or meta.get('first_round_extra'):
            raise ValueError(f'{directory}: diagnostics cannot be included in timings')
        session = meta['environment'].get('CUDA_MPS_PIPE_DIRECTORY')
        if not session:
            raise ValueError(f'{directory}: missing MPS session identifier')
        block = sessions.setdefault(session, len(sessions))
        signature = {k:meta[k] for k in ('sha256','baseline','candidate','calibration',
                                         'ranks','threads','settings','limits')}
        ref = signature['reference'] = meta.get('reference','fp64')
        signature['input_overrides'] = meta.get('input_overrides', {})
        signature['case_environment'] = meta.get('case_environment', {})
        if ref not in ('fp64','K0R64') or ref in meta['cases']:
            raise ValueError(f'{directory}: invalid reference')
        signature['env'] = {k:v for k,v in meta['environment'].items() if not k.startswith('CUDA_MPS_')}
        if layout is not None and signature != layout:
            raise ValueError(f'{directory}: conditions changed')
        layout = signature
        if layout['limits'] != LIMIT:
            raise ValueError('numerical limits changed')
        batch = load_runs(directory)
        rounds = range(-meta['warmup'],meta['repeats'])
        if meta['warmup'] < 0 or meta['repeats'] < 1 or not meta['cases']:
            raise ValueError(f'{directory}: invalid run dimensions')
        expected = {(i,k) for i in rounds for k in meta['cases']}
        once = meta.get('single_reference', '--single-reference' in meta.get('command', ()))
        expected.update((i,ref) for i in rounds if not once or i == rounds.start)
        found = [(row['round'],row['label']) for row in batch]
        if len(set(found)) != len(found) or set(found) != expected:
            raise ValueError(f'{directory}: missing or repeated measurements')
        for i in rounds:
            indices = sorted(row['index'] for row in batch if row['round']==i)
            if indices != list(range(len(indices))):
                raise ValueError(f'{directory}: inconsistent run order')
        for row in batch:
            if row.get('accepted'):
                delta = row.get('delta',{})
                if (not row.get('converged') or row.get('error') or set(delta) != set(LIMIT)
                        or any((x is None and k not in ('stress','site_occupation','occupation_eigenvalue'))
                               or (x is not None and not 0 <= x <= LIMIT[k]) for k,x in delta.items())):
                    raise ValueError(f"{directory}: inconsistent acceptance for {row['label']}")
        references = [x for x in batch if x['label']==ref]
        if not references or not all(x.get('accepted') for x in references):
            raise ValueError(f'{directory}: no stable converged reference')
        # A metastable magnetic solution may be self-consistent within
        # each startup and still differ from the other startups.
        for x in references:
            if anchor is None:
                anchor = x
            elif any(v is not None and not 0<=v<=LIMIT[k]
                     for k,v in differences(x,anchor).items()):
                raise ValueError(f'{directory}: reference changed between runs')
        for x in batch:
            if x['round']<0:
                continue
            key = (directory.resolve(),x['round'],x['label'])
            rows.append(dict(x, group=block, pair=key[:2],reference=ref))
    if len({(x['pair'],x['label']) for x in rows}) != len(rows):
        raise ValueError('a run was included twice')
    return rows


def interval(deltas, seed=91982, count=20000):
    """Cluster bootstrap, keeping all pairs in a sampled startup together."""
    if len(deltas)<2:
        return None
    blocks = [(math.fsum(v),len(v)) for v in deltas.values()]
    rng = random.Random(seed)
    estimates = []
    for _ in range(count):
        sample = rng.choices(blocks,k=len(blocks))
        estimates.append(math.fsum(total for total,_ in sample)/sum(n for _,n in sample))
    pct = statistics.quantiles(estimates, n=40, method='inclusive')
    return [pct[0],pct[-1]]


def ratio_interval(blocks, seed=91982, count=20000):
    """Ratio of paired arithmetic means, resampling intact MPS startups."""
    if len(blocks)<2:
        return None
    totals = [(math.fsum(a for a,_ in values), math.fsum(b for _,b in values))
              for values in blocks.values()]
    rng = random.Random(seed)
    estimates = []
    for _ in range(count):
        sample = rng.choices(totals,k=len(totals))
        estimates.append(math.fsum(b for _,b in sample)/math.fsum(a for a,_ in sample))
    pct = statistics.quantiles(estimates, n=40, method='inclusive')
    return [pct[0],pct[-1]]


def compare(rows,control,label,seed=91982):
    left = {r['pair']:r for r in rows if r['label']==control}
    right = {r['pair']:r for r in rows if r['label']==label}
    if not left or left.keys()!=right.keys():
        raise ValueError(f'inconsistent pair sets for {control}, {label}')
    n = len(right)
    result = dict(control=control,candidate=label,pairs=n,
                  sessions=len({r['group'] for r in left.values()}),
                  candidate_first=sum(right[k]['index']<v['index'] for k,v in left.items()),
                  control_failed=sum(not r['accepted'] for r in left.values()),
                  failed=sum(not r['accepted'] for r in right.values()),
                  unconverged=sum(r.get('converged') is False for r in right.values()),
                  missing=sum('converged' not in r for r in right.values()),
                  violations=sum(r.get('converged') and not r['accepted']
                                 for r in right.values() if 'converged' in r),
                  eligible=False)
    for key in LIMIT:
        values = [r['delta'][key] for r in right.values()
                  if r.get('delta',{}).get(key) is not None]
        result['max_'+key] = max(values, default=None)
    for name,keys in [('spin',('local_spin','total_spin')),
                      ('other',[k for k in LIMIT if k not in ('local_spin','total_spin')])]:
        result[name+'_violations']=sum(
            any((x:=r.get('delta',{}).get(k)) is not None and not 0 <= x <= LIMIT[k] for k in keys)
            for r in right.values() if r.get('converged'))
    if result['control_failed'] or result['failed']:
        return result
    deltas = defaultdict(list)
    pairs = defaultdict(list)
    for k,v in left.items():
        deltas[v['group']].append(right[k]['wall_s']-v['wall_s'])
        pairs[v['group']].append((v['wall_s'],right[k]['wall_s']))
    for name,table in [('control',left),('trial',right)]:
        times = [r['wall_s'] for r in table.values()]
        if not all(math.isfinite(t) and t>0 for t in times):
            raise ValueError('invalid timing')
        result[name+'_mean_s']=statistics.mean(times)
        result[name+'_median_s']=statistics.median(times)
        result[name+'_max_s']=max(times)
        result[name+'_mean_steps']=statistics.mean(r['steps'] for r in table.values())
        for key in ('peak_device_MiB','peak_group_rss_MiB'):
            result[name+'_'+key]=max((r[key] for r in table.values() if r.get(key) is not None),default=None)
    ci = interval(deltas,seed)
    diff = statistics.mean(x for block in deltas.values() for x in block)
    result.update(delta_s=diff,change_pct=100*diff/result['control_mean_s'],interval_s=ci,
                  ratio=result['trial_mean_s']/result['control_mean_s'],interval_ratio=ratio_interval(pairs,seed),
                  slow=sum(right[k]['wall_s']/v['wall_s'] >= 1.3 for k,v in left.items()),
                  eligible=bool(n>=30 and ci and ci[1]<0))
    return result


def export(rows, path):
    fields=['group','round','index','label','reference','accepted','converged','first','steps','wall_s',
            'rank_max_s','peak_device_MiB','peak_group_rss_MiB','solves','warm','once','twice',
            'attempted','added','local_fp64','global_fp64','projected','in_domain','projection_s',
            'check_rank_s','energy','potential','electrons','error']
    with path.open('x', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields+['delta_'+k for k in LIMIT])
        w.writeheader()
        for row in rows:
            out={k:row.get(k) for k in fields}
            out.update({'delta_'+k:v for k,v in row.get('delta',{}).items()})
            w.writerow(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sessions',type=Path,nargs='+',help='fresh output folders from benchmark_scf_v3.py')
    p.add_argument('--control',default='baseline')
    p.add_argument('--seed',type=int,default=91982)
    p.add_argument('--csv',type=Path)
    args=p.parse_args()
    rows=read_sessions(args.sessions)
    if args.csv:
        export(rows,args.csv)
    results=[compare(rows,args.control,k,args.seed) for k in sorted({x['label'] for x in rows})
             if k not in (args.control,rows[0]['reference'])]
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
