#!/usr/bin/env python3
"""Compare early FP64 confirmation and Pulay retention from the same Al108 state.

Use a dedicated CUDA binary built with -DOPENMX_TEST_SCF_CHECKPOINT=36
(or 38 for the second shadow comparison). The initialization prefix is
re-executed in each process. Only compare the suffix for this diagnostic.
Only consume snapshots produced here, within one private output directory.
"""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from benchmark_adaptive_scf import LIMIT, differences, digest, launch


def schedule(after=36):
    yield 'capture', 0, -1, 0
    if after==36:
        for step in (0, 37, 39, 40):
            for keep in (-1, 2, 0):
                yield f'{step}-{keep}', step, keep, 0
        yield 'drop37', 0, 0, 37
    else:
        yield '0--1', 0, -1, 0
        yield '39--1', 39, -1, 0
    yield 'shadow', 0, -1, 0


def read_trace(log):
    lines = {}
    state = None
    for kind, line in re.findall(r'<(scf_trace|adaptive_scf)> ([^\n<]+)', log):
        fields = dict(re.findall(r'(\w+)=(\S+)', line))
        if 'checkpoint' in fields:
            state = fields
            continue
        if 'total_moment' in fields:
            if not lines:
                raise ValueError('magnetization before the first SCF step')
            fields['moments']=str(max(lines))
            fields['total']=fields.pop('total_moment')
        if 'mix' in fields:
            key = 'step'
        elif kind == 'scf_trace':
            key = next((k for k in ('begin','decision','pulay','grid','moments','stop','forecast') if k in fields), None)
            if not key:
                continue
        else:
            continue
        i = int(fields[key])
        target = lines.setdefault(i, {})
        label = key if key != 'stop' else 'stop_'+fields['site']
        if label in target:
            raise ValueError(f'duplicate record {label}, step {i}')
        target[label] = fields
    if not lines or sorted(lines) != list(range(1, max(lines)+1)) or any(
            not {'decision','stop_end','begin'} <= set(row) for row in lines.values()):
        raise ValueError('missing SCF decision data')
    return state, lines


def metrics(folder, after=36):
    state, logs = read_trace((folder/'log').read_text(errors='replace'))
    start = next((i for i, r in logs.items() if int(r['begin']['usage'])), None)
    if not start or start <= after or not state or int(state['checkpoint']) != after:
        raise ValueError('missing or premature confirmation')
    tail = {i:r for i,r in logs.items() if i >= start}
    zero = next((i for i,r in tail.items() if 'pulay' in r and float(r['pulay']['old'])==0), None)
    return dict(start=start, end=max(logs), fp64=len(tail), after_split_s=sum(
        float(r['stop_end']['total']) for i,r in logs.items() if i > after),
        first_zero=zero, norm_fail=sum(int(r['decision']['norm_ok'])==0 for r in tail.values()),
        energy_fail=sum(int(r['decision']['energy_ok'])==0 for r in tail.values()),
        linear=sum(int(r.get('pulay',{}).get('linear',0)) for i,r in logs.items() if i>after),
        resets=sum(int(r['stop_end']['reset']) for i,r in logs.items() if i>after),
        old_at_end=float(tail[max(logs)]['pulay']['old']), first_rows=int(logs[start]['pulay']['rows']),
        checkpoint_band=state['band'], checkpoint_norm=state['norm'])


def compare_replay(capture, replay, after):
    if capture.keys()!=replay.keys():
        raise ValueError('unchanged replay ended at a different step')
    peak=0.
    for i, row in capture.items():
        if i<=after:
            continue
        other=replay[i]
        for event,fields in [('begin',('start','usage')),('decision',('norm_ok','energy_ok')),
                             ('stop_end',('out','reservation'))]:
            if any(row[event][k]!=other[event][k] for k in fields):
                raise ValueError(f'changed {event} in unchanged replay at step {i}')
        diff=abs(float(row['decision']['band'])-float(other['decision']['band']))
        if not diff<float(row['decision']['criterion']):
            raise ValueError(f'unchanged replay exceeded the energy criterion at step {i}')
        peak=max(peak,diff)
    return peak


def shadow_test(mixed, short, continued, step):
    # The step limit forces the short run through the full reference
    # density/force calculation. Never use that truncated run as a
    # converged reference, even if its final energy happens to agree.
    if (int(mixed[step]['begin']['start'])!=0 or int(short[step]['begin']['start'])!=step
            or int(continued[step]['begin']['start'])!=step or max(short)!=step
            or step+1 not in continued):
        raise ValueError('inconsistent shadow schedule')
    for key in ('prev', 'norm', 'criterion'):
        if len({r[step]['decision'][key] for r in (mixed, short, continued)}) != 1:
            raise ValueError(f'shadow comparison has different inputs: {key}')
    decision=short[step]['decision']
    # The short run reaches its limit. Check that it actually executed
    # the reference solve used in the continuing run at this step.
    reference_delta = float(decision['band']) - float(continued[step]['decision']['band'])
    if (int(mixed[step]['begin']['usage']) or not int(short[step]['begin']['usage'])
            or not int(continued[step]['begin']['usage'])
            or not abs(reference_delta) < float(decision['criterion'])):
        raise ValueError('inconsistent shadow reference solve')
    following=continued[step+1]['decision']
    instantaneous=float(decision['band'])-float(mixed[step]['decision']['band'])
    same=abs(instantaneous)<float(decision['criterion']) and int(decision['norm_ok'])==1
    passed=bool(int(following['energy_ok']) and int(following['norm_ok']))
    return dict(same_input_delta=instantaneous,reference_delta=reference_delta,
                next_delta=float(following['delta']),
                same_input_passed=same,next_passed=passed,false_stop=same and not passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mpiexec',default='mpirun --bind-to none')
    parser.add_argument('--rank-prefix',default='')
    parser.add_argument('--after',type=int,choices=(36,38),default=36)
    parser.set_defaults(ranks=8, threads=2, cpu=False, gpu=None, timeout=300)
    args = parser.parse_args()
    args.candidate = args.candidate.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    (args.output/'DFT_DATA19').symlink_to(ROOT/'DFT_DATA19', target_is_directory=True)
    data = 'DATA.PATH ../DFT_DATA19\n' + (ROOT/'benchmarks/inputs/adaptive/Al108k2.dat').read_text()
    data += '\nscf.Adaptive.Trace on\n'
    snapshots, traces = {}, {}
    results = {}
    for label, start, keep, cut in schedule(args.after):
        def setup(folder):
            if label == 'capture':
                (folder/'scf.capture').touch()
            else:
                for path in snapshots:
                    (folder/path.name).symlink_to(path)

        directory = args.output/label
        overrides = (f'scf.Adaptive.ConfirmStart {start}\nscf.Adaptive.ConfirmKeep {keep}\n'
                     f'scf.Adaptive.TrimAt {cut}\n')
        text=data
        if label=='shadow':
            text,n=re.subn(r'^scf\.maxIter\s+\d+',f'scf.maxIter {args.after+1}',data,flags=re.I|re.M)
            if n!=1:
                raise ValueError('expected one explicit step limit')
        run = launch(args, directory, 'off', text + overrides, setup)
        if label == 'capture':
            original=run
            snapshots = {f:digest(f) for f in directory.glob('scf.state.*')}
            if len(snapshots) != args.ranks:
                raise ValueError('wrong number of snapshots')
        row = metrics(directory,args.after)
        state,traces[label]=read_trace((directory/'log').read_text(errors='replace'))
        if int(state['read'])!=int(label!='capture'):
            raise ValueError('incorrect snapshot direction')
        if label=='0--1':
            row['max_replay_difference']=compare_replay(traces['capture'],traces[label],args.after)
        if label=='shadow':
            step=args.after+1
            row.update(shadow_test(traces['capture'],traces[label],traces[f'{step}--1'],step))
        delta=differences(run,original)
        row['vs_capture']=delta
        row['within_limits']=all(v is None or 0<=v<=LIMIT[k] for k,v in delta.items())
        if results:
            for field in ['checkpoint_band','checkpoint_norm']:
                if row[field] != results['capture'][field]:
                    raise ValueError('replay did not restore the captured state')
        print(label, row, flush=True)
        results[label] = dict(row, converged=run['converged'])
        (args.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    if any(digest(f)!=expected for f,expected in snapshots.items()):
        raise ValueError('snapshot changed')
    return int(any(not row['converged'] or not row['within_limits']
                   for label,row in results.items() if label!='shadow'))


if __name__ == '__main__':
    raise SystemExit(main())
