#!/usr/bin/env python3
"""Randomized complete SCFs for the 5/7-product experiment, one MPS session.

Run from a private MPS launcher. Inputs are the probes used by
benchmark_adaptive_scf. Do not train the forecast on these timing runs.
A failed, slow or unconverged run stays in runs.json.
"""
import argparse
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import random
import re
import sys

from benchmark_adaptive_scf import LIMIT, ROOT, differences, digest, launch
from calibrate_scf_oa import keywords, SCHEMES


@dataclass(frozen=True)
class Case:
    mode: str
    products: int = 7
    selection: str = 'legacy'
    confirm: int = 0
    keep: int = -1
    horizon: int = 0
    history: int = 0
    every_pulay: int = 0
    extra: str = ''
    native: bool = False

    def input(self, data):
        for key, value in [('History', self.history), ('EveryPulay', self.every_pulay)]:
            if value:
                data, changed = re.subn(rf'^scf\.Mixing\.{key}[ \t]+\d+[ \t]*$',
                                        f'scf.Mixing.{key} {value}', data, flags=re.I|re.M)
                if changed != 1:
                    raise ValueError(f'expected one explicit scf.Mixing.{key}')
        return data

    def settings(self, calibration, scheme, path):
        if self.mode in ('fp64', 'baseline'):
            return ''
        text = f'scf.Adaptive.OASelection {self.selection}\n'
        if self.confirm:
            text += f'scf.Adaptive.ConfirmStart {self.confirm}\n'
        if self.horizon:
            text += f'scf.Adaptive.ConfirmHorizon {self.horizon}\n'
        if self.keep >= 0:
            text += f'scf.Adaptive.ConfirmKeep {self.keep}\n'
        if self.selection == 'projected':
            text += keywords(calibration, self.products, scheme, path)
        if self.native:
            text += 'scf.fp32.enable off\nscf.gemmul8.enable off\n'
        return text+self.extra

    def environment(self):
        if self.native:
            return dict(OPENMX_EIGEN_REFINE='0', OPENMX_CUSOLVER_EMULATION='0')
        if self.mode in ('fp64', 'baseline'):
            return {}
        return dict(OPENMX_EIGEN_REFINE_PRODUCTS=str(self.products))


def cases():
    table = {'fp64': Case('fp64'), 'baseline': Case('baseline')}
    table['baseline9'] = Case('baseline', history=9)
    # Input-only controls on the unmodified application.
    for mode in ('fp64', 'baseline'):
        table[mode+'P2'] = Case(mode, every_pulay=2)
    table['interval'] = Case('mixing', extra='scf.Adaptive.OrbitalInterval on\n')
    table['K0'] = Case('mixing')
    for level,name in enumerate(('split','extended'),1):
        width=f'scf.Adaptive.SpinMix {name}\n'
        prior=width+'scf.Adaptive.MagneticPrior 0.25\n'
        table[f'K{level}']=Case('mixing',extra=width)
        table[f'K{level}low']=Case('mixing',extra=prior)
        table[f'K{level}fixed']=Case('mixing',extra=prior+'scf.Adaptive.MagneticFixedRange on\n')
        table[f'K{level}constant']=Case('mixing',extra=width+'scf.Adaptive.MagneticConstantMetric on\n')
    # Full-range mixing keeps adjusting the widths at small residuals.
    # Give its native-FP64 control a distinct label: it uses the candidate
    # mixer and must never be reported as the unmodified fp64 baseline.
    for name in ('K0', 'K1', 'K2', 'K1low', 'K2low'):
        full=replace(table[name],extra=table[name].extra+'scf.Adaptive.ReleaseRatio 0\n')
        table[name+'R']=full
        table[name+'R64']=replace(full,native=True)
        table[name+'RH2']=replace(full,horizon=2)
        table[name+'R-5']=replace(full,products=5)
        for suffix, base in [('', table[name]), ('R', full)]:
            key = name + suffix + 'S'
            screened = replace(base, extra=base.extra+'scf.Adaptive.ChargeScreening on\n')
            table[key] = screened
            table[key+'64'] = replace(screened, native=True)
            table[key+'-5'] = replace(screened, products=5)
    for products in (7, 5):
        for label, mode in zip('ABCDEF', ('off', 'mixing', 'oa', 'sequential', 'oa', 'sequential')):
            policy = 'legacy' if label < 'C' else 'checked2' if label < 'E' else 'projected'
            table[f'{label}{products}'] = Case(mode, products, policy)
        for h in (1, 2, 3):
            table[f'H{h}-{products}'] = Case('off', products, horizon=h)
        table[f'L9-{products}'] = Case('off', products, history=9)
        table[f'L9H2-{products}'] = Case('off', products, history=9, horizon=2)
        for label,mode in [('B','mixing'),('E','oa'),('F','sequential')]:
            table[f'{label}H2-{products}'] = Case(mode,products,
                'legacy' if label=='B' else 'projected',horizon=2)
        for step in (37, 39, 40):
            for keep in (-1, 2, 0):
                table[f'S{step}K{keep}-{products}'] = Case('off', products, confirm=step, keep=keep)
    return table


def check(row, ref):
    if not ref or not ref.get('converged') or not row.get('converged'):
        return False
    delta = differences(row, ref)
    row['delta'] = delta
    return all(v is None or (math.isfinite(v) and v <= LIMIT[k]) for k, v in delta.items())


def detailed_output(path):
    text = path.read_text(errors='replace')
    first = re.findall(r'FP64 confirmation started at step (\d+)', text)
    records = re.findall(r'<adaptive_scf> inspect=([^\n]+)', text)
    result = dict(first=int(first[-1]) if first else None)
    for name in ['projected', 'projection_s', 'attempted', 'in_domain']:
        result[name] = sum(float(v) for line in records for v in re.findall(rf'\b{name}=(\S+)', line))
    return result


def run(args):
    data = args.input.read_text()
    if (not re.search(r'^\s*System\.Name\s+probe\s*$', data, re.I | re.M) or
            re.search(r'^\s*(DATA\.PATH|scf\.(adaptive\S*|eigen\.lib|fp32\.enable|gemmul8\.enable))\s',
                      data, re.I | re.M)):
        raise ValueError('expected an adaptive probe without precision, adaptive or solver overrides')
    if any(key in os.environ for key in ('OPENMX_EIGEN_REFINE', 'OPENMX_EIGEN_REFINE_PRODUCTS',
                                          'OPENMX_CUSOLVER_EMULATION', 'LD_PRELOAD')):
        raise ValueError('unexpected eigensolver override or interposer')
    if args.force_small:
        os.environ.update(OPENMX_BAND_GPU_SWITCH_NUM='1', OPENMX_BAND_NONCOL_GPU_SWITCH_NUM='1')
    calibration = json.loads(args.calibration.read_text()) if args.calibration else []
    table = cases()
    settings = {k: table[k].settings(calibration, args.scheme, args.path)
                for k in [*args.cases,args.reference]}
    args.baseline, args.candidate = args.baseline.resolve(), args.candidate.resolve()
    args.output.mkdir(parents=True)
    (args.output / 'DFT_DATA19').symlink_to(ROOT / 'DFT_DATA19', target_is_directory=True)
    meta = dict(input=args.input.name, sha256=digest(args.input), baseline=digest(args.baseline),
                candidate=digest(args.candidate), calibration=digest(args.calibration) if args.calibration else None,
                cases=args.cases, ranks=args.ranks, threads=args.threads, command=sys.argv, settings=settings,
                reference=args.reference, single_reference=args.single_reference,
                seed=args.seed, warmup=args.warmup, repeats=args.repeats, limits=LIMIT,
                environment={k: v for k, v in os.environ.items()
                             if k.startswith(('OPENMX_', 'CUDA_MPS_', 'OMP_', 'UCX_'))})
    meta['input_overrides'] = {
        k: dict(history=table[k].history, every_pulay=table[k].every_pulay)
        for k in settings if table[k].history or table[k].every_pulay}
    (args.output / 'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    inputs = {k:'DATA.PATH ../DFT_DATA19\n'+table[k].input(data)+'\n'+text
              for k,text in settings.items()}
    rng = random.Random(args.seed)
    rows = []
    ref = None
    for r in range(-args.warmup, args.repeats):
        order = list(args.cases)
        rng.shuffle(order)
        if r == -args.warmup:
            order.insert(0, args.reference)
        elif not args.single_reference:
            order.insert(rng.randrange(len(order)+1), args.reference)
        for index, label in enumerate(order):
            case = table[label]
            overrides = case.environment()
            directory = args.output / f'{r:03d}-{label}'
            row = dict(round=r, index=index, label=label, accepted=False)
            try:
                os.environ.update(overrides)
                result = launch(args, directory, case.mode, inputs[label])
                row.update(result, **detailed_output(directory/'log'))
                if label == args.reference and row['converged'] and (not ref or ref['round'] < 0 <= r):
                    ref = row
            except (ValueError, OSError, TimeoutError) as exc:
                row['error'] = str(exc)
            finally:
                for key in overrides:
                    os.environ.pop(key, None)
            rows.append(row)
            if ref:
                for obs in rows:
                    try:
                        obs['accepted'] = check(obs, ref)
                    except ValueError as exc:
                        obs['error'] = str(exc)
            print(args.input.stem, r, label, 'ok' if row['accepted'] else 'FAILED', row.get('first'),
                  row.get('steps'), row.get('wall_s'), row.get('once'), row.get('error', ''), flush=True)
            tmp = args.output / 'runs.tmp'
            tmp.write_text(json.dumps(rows, allow_nan=False)+'\n')
            tmp.replace(args.output/'runs.json')
    return int(any(not row['accepted'] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--path', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--scheme', choices=SCHEMES, default='raw2')
    parser.add_argument('--ranks', type=int, default=8)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--mpiexec', default='mpirun --bind-to none')
    parser.add_argument('--rank-prefix', default='')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--force-small', action='store_true')
    parser.add_argument('--single-reference', action='store_true')
    parser.add_argument('--reference', choices=('fp64','K0R64'), default='fp64',
                        help='K0R64 is the experimental, full-range FP64 mixer for difficult magnets')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--seed', type=int, default=20261220)
    parser.add_argument('--cases', nargs='+', choices=list(cases()),
                        default=['baseline']+[f'{a}{p}' for p in [7, 5] for a in 'ABCDEF'])
    parser.set_defaults(cpu=False)
    args = parser.parse_args()
    if min(args.ranks, args.threads, args.timeout, args.repeats) < 1 or args.warmup < 0:
        parser.error('invalid run dimensions')
    if len(set(args.cases)) != len(args.cases) or args.reference in args.cases:
        parser.error('duplicate case or reference')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
