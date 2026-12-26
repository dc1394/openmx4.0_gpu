#!/usr/bin/env python3
"""Matched DIISK width probes. Requires -DOPENMX_TEST_SCF_WIDTH=ON.

Save the nonmagnetic Band state immediately before each marked update. Rerun
the prefix, restore one snapshot, and hold the native width for N updates.
Also replay an unchanged control. Diagnostic times include I/O, never pool
these jobs with timed comparisons. Inputs must be trusted, fresh probes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from scf_trace import read_trace
from benchmark_adaptive_scf import ROOT, bundled_libraries, differences, digest, launch
from report_scf_v7 import records


def snapshot_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def comparison(original, replay, split, hold, horizon=4):
    """Never match a prediction to a later Pulay event across a missing step."""
    base = original[split]
    test = replay[split]
    for key, fields in [('pulay', ('history', 'rows', 'c', 'screen2')),
                        ('autopath', ('alpha0', 'q0', 'r', 'derivative', 'dN', 'min_g2')),
                        ('stop_end', ('norm_after', 'shift'))]:
        for field in fields:
            if base[key][field] != test[key][field]:
                raise ValueError(f'{split}: changed pre-update {field}')
    for i in range(split, split + hold):
        if float(replay[i]['pulay']['alpha']) != float(replay[i]['autopath']['alpha0']):
            raise ValueError(f'{i}: failed to apply nominal width')
    if not hold and base['pulay']['alpha'] != test['pulay']['alpha']:
        raise ValueError(f'{split}: changed width on unchanged replay')

    def trajectory(log):
        return [dict(step=j, r=float(log[j]['autopath']['r']), low_n=float(log[j]['grid']['low_n']),
                     B=float(log[j]['stop_end']['norm_after']), alpha=float(log[j]['pulay']['alpha']),
                     screen2=float(log[j]['pulay']['screen2']))
                for j in range(split, split + horizon + 1)]
    branches = [trajectory(trace) for trace in (original, replay)]
    deltas=[]
    for i in range(split + 1, split + horizon + 1):
        delta = abs(float(original[i]['decision']['band']) - float(replay[i]['decision']['band']))
        deltas.append(delta)
        if not hold and not delta < float(original[i]['decision']['criterion']):
            raise ValueError(f'{i}: unchanged replay failed the energy check')
    candidate, nominal = (b[1]['r'] for b in branches)
    fit = base['autopath']
    return dict(split=split, hold=hold, q0=float(fit['q0']), q=float(fit['q']),
                fallback=int(base['step']['fallback']), release=int(base['step']['release']),
                changed=fit['alpha'] != fit['alpha0'],
                predicted_5pct=float(fit['q']) < min(float(fit['r']), 0.95*float(fit['q0'])),
                abs_delta_band=deltas,
                observed_delta=candidate-nominal, estimated=branches[0], replay=branches[1])


def evidence(log):
    counts,=records(log,r'<scf_products> four=')
    if int(counts['seven']):
        raise ValueError('unexpected 7-product path')
    return dict(products={k:int(v) for k,v in counts.items()},
                updates={int(r['step']):r for r in records(log,r'<scf_verify> step=')})


def check_nominal(held, direct, forced_update, direct_update):
    if 'step' in direct or 'autopath' in direct or 'grid' in direct:
        raise ValueError('expected a direct update with the response disabled')
    if held['pulay']!=direct['pulay'] or held['step']['forced']!='1':
        raise ValueError('inconsistent Pulay baseline for bypass')
    if held['stop_end']['norm_after']!=direct['stop_end']['norm_after']:
        raise ValueError('different initial residuals for bypass')
    if direct_update['density']!=forced_update['density']:
        raise ValueError('the estimator changed a nominal density update')


def run(args):
    for key in ('OPENMX_EIGEN_REFINE', 'OPENMX_EIGEN_REFINE_PRODUCTS',
                'OPENMX_CUSOLVER_EMULATION', 'LD_PRELOAD'):
        if key in os.environ:
            raise ValueError('unexpected precision override: '+key)
    data = args.input.read_text()
    if (not re.search(r'^\s*System\.Name\s+probe\s*$', data, re.I | re.M) or
            re.search(r'^\s*(DATA\.PATH|scf\.(adaptive\S*|eigen\.lib|fp32\.enable|gemmul8\.enable))\s',
                      data, re.I | re.M)):
        raise ValueError('expected an adaptive probe without solver or experiment overrides')
    screening = 'off' if args.no_screening else 'on'
    data = ('DATA.PATH ../DFT_DATA19\n'+data+'\nscf.Adaptive.OASelection legacy\n'
            'scf.Adaptive.VerifyUpdate on\nscf.Adaptive.CountProducts on\n'
            f'scf.Adaptive.ChargeScreening {screening}\nscf.Adaptive.Trace on\n')
    args.output = args.output.resolve()
    args.candidate = args.candidate.resolve()
    args.output.mkdir(parents=True, mode=0o700)
    (args.output/'DFT_DATA19').symlink_to(ROOT/'DFT_DATA19', target_is_directory=True)
    os.environ.update(OPENMX_EIGEN_REFINE_PRODUCTS='5', SCF_TEST_WIDTH_STEPS=','.join(map(str, args.split)))
    if args.force_small:
        os.environ['OPENMX_BAND_GPU_SWITCH_NUM'] = '1'
    os.environ.pop('SCF_TEST_WIDTH_READ', None)
    os.environ.pop('SCF_TEST_WIDTH_HOLD', None)
    os.environ.pop('SCF_TEST_WIDTH_BYPASS', None)
    capture = args.output/'capture'
    original = launch(args, capture, 'mixing', data)
    log = (capture/'log').read_text(errors='replace')
    _, baseline = read_trace(log)
    recorded = [int(x) for x in re.findall(r'<scf_trace> checkpoint=(\d+) read=0', log)]
    if recorded != args.split:
        raise ValueError('missing pre-mixing snapshots, check build and SCF convergence')
    files = {f.name: snapshot_hash(f) for f in sorted(capture.glob('scf.width.*'))}
    if len(files) != len(args.split)*args.ranks:
        raise ValueError('incomplete rank coverage')
    report = dict(command=sys.argv, input=digest(args.input), executed_input=digest(capture/'input.dat'),
                  libraries=bundled_libraries(args.candidate),
                  executable=digest(args.candidate), screening=screening, snapshot=files, comparisons=[],
                  converged=original['converged'], steps=original['steps'],
                  capture=evidence(log),capture_log=digest(capture/'log'))
    (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('capture', recorded, 'SCF', original['steps'], flush=True)
    for step in args.split:
        for hold in ([0] if step == args.split[0] else []) + args.hold:
            os.environ.update(SCF_TEST_WIDTH_READ=str(step), SCF_TEST_WIDTH_HOLD=str(hold))
            directory = args.output/f'{step}-hold{hold}'

            def link(folder):
                for rank in range(args.ranks):
                    name = f'scf.width.{step}.{rank}'
                    (folder/name).symlink_to(capture/name)

            replay = launch(args, directory, 'mixing', data, link)
            if digest(directory/'input.dat') != report['executed_input']:
                raise ValueError('changed input on replay')
            replay_log = (directory/'log').read_text(errors='replace')
            checkpoint, trace = read_trace(replay_log)
            if not checkpoint or checkpoint['read'] != '1' or int(checkpoint['checkpoint']) != step:
                raise ValueError(f'{step}: did not read snapshot')
            result = comparison(baseline, trace, step, hold, args.horizon)
            audit=evidence(replay_log)
            same=(report['capture']['updates'][step]['density']==audit['updates'][step]['density'])
            if not hold and not same:
                raise ValueError(f'{step}: unchanged replay did not reproduce the mixed density')
            result.update(steps=replay['steps'], converged=replay['converged'],
                          same_density_at_split=same,log_sha256=digest(directory/'log'),**audit,
                          delta_vs_capture=differences(replay, original))
            report['comparisons'].append(result)
            (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
            print(step, hold, 'SCF', replay['steps'], 'delta r', result['observed_delta'], flush=True)
            if args.check_nominal and step==args.split[0] and hold==1:
                folder=args.output/f'{step}-direct'
                os.environ['SCF_TEST_WIDTH_BYPASS']='1'
                try:
                    direct=launch(args,folder,'mixing',data,link)
                finally:
                    os.environ.pop('SCF_TEST_WIDTH_BYPASS')
                text=(folder/'log').read_text(errors='replace')
                saved,events=read_trace(text)
                if saved!=checkpoint or digest(folder/'input.dat')!=report['executed_input']:
                    raise ValueError('different initial state for bypass')
                proof=evidence(text)
                check_nominal(trace[step],events[step],audit['updates'][step],proof['updates'][step])
                report['direct']=dict(split=step,steps=direct['steps'],log_sha256=digest(folder/'log'),**proof)
                (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
                print(step,'direct update matches forced nominal',proof['updates'][step]['density'],flush=True)
    if any(snapshot_hash(capture/name) != value for name, value in files.items()):
        raise ValueError('snapshot modified during replay')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mpiexec', default='mpirun --bind-to none')
    parser.add_argument('--rank-prefix', default='')
    parser.add_argument('--ranks', type=int, default=8)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--split', nargs='+', type=int, required=True)
    parser.add_argument('--hold', nargs='+', type=int, default=[1])
    parser.add_argument('--horizon', type=int, choices=(3, 4, 5), default=4)
    parser.add_argument('--force-small', action='store_true')
    parser.add_argument('--no-screening', action='store_true',
                        help='replay B5 with charge screening off on both branches')
    parser.add_argument('--check-nominal', action='store_true',
                        help='also compare the first one-step hold to a direct native update')
    parser.set_defaults(cpu=False, gpu=None)
    args = parser.parse_args()
    if args.check_nominal and not (args.no_screening and 1 in args.hold):
        parser.error('--check-nominal requires --no-screening and a one-step hold')
    if (args.split != sorted(set(args.split)) or min(args.split) < 3 or min(args.hold) < 1 or
            max(args.hold) > args.horizon or len(set(args.hold)) != len(args.hold)):
        parser.error('use unique, ascending split steps >= 3 and holds between 1 and horizon')
    run(args)
