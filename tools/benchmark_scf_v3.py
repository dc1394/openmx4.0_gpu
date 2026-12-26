#!/usr/bin/env python3
"""Randomized complete SCFs for the 5/7-product experiment, one MPS session.

Run from a private MPS launcher. Inputs are the probes used by
benchmark_adaptive_scf. Do not train the forecast on these timing runs.
A failed, slow or unconverged run stays in runs.json.
"""
import argparse
from dataclasses import dataclass, replace
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

from benchmark_adaptive_scf import LIMIT, ROOT, bundled_libraries, differences, digest, launch, solver_input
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
    # v7 stage 0a uses only switches already supported by d8a728c3.
    for key in ('A5', 'B5', 'K0S-5'):
        table[key+'T'] = replace(table[key], extra=table[key].extra+'scf.Adaptive.Trace on\n')
    for ratio in ('0', '0.005', '0.05', '0.5', '1'):
        table['B5R'+ratio] = replace(table['B5'], extra=f'scf.Adaptive.ReleaseRatio {ratio}\n')
    table['K0S-L9'] = replace(table['K0S'], history=9)
    for key, base, width in [('N0','B5','none'), ('NS','K0S-5','none'),
                             ('First','B5','first'), ('Later','B5','later')]:
        table[key] = replace(table[base], extra=table[base].extra+f'scf.Adaptive.Width {width}\n')
    table['Gain5'] = replace(table['B5'], extra='scf.Adaptive.MinGain 0.05\n')
    for key, mode in [('Shadow5','shadow'), ('Auto5','on'), ('Single5','on'), ('Dry5','on')]:
        base = table['B5' if key=='Dry5' else 'K0S-5']
        extra = base.extra+f'scf.Adaptive.AutoPath {mode}\n'
        if key=='Single5':
            extra += 'scf.Adaptive.AutoPath.Single on\n'
        table[key] = replace(base, extra=extra)
    for key in ('A5', 'N0', 'B5', 'K0S-5', 'Auto5'):
        table[key+'P'] = replace(table[key], extra=table[key].extra+'scf.Adaptive.Profile on\n')
    for key in ('K0S-5', 'Auto5', 'NS'):
        table[key+'L9'] = replace(table[key], history=9)
    for key in ('Shadow5', 'Auto5', 'N0', 'NS'):
        table[key+'T'] = replace(table[key], extra=table[key].extra+'scf.Adaptive.Trace on\n')
    # One-off update comparisons can share a startup with timed DNA probes.
    for key in ('A5', 'Auto5', 'Shadow5', 'K0S-5'):
        table[key+'V'] = replace(table[key+'T'], extra=table[key+'T'].extra+'scf.Adaptive.VerifyUpdate on\n')
    return table


def check(row, ref):
    if not ref or not ref.get('converged') or not row.get('converged'):
        return False
    delta = differences(row, ref)
    row['delta'] = delta
    return all(v is None or (math.isfinite(v) and v <= LIMIT[k]) for k, v in delta.items())


def material_hashes(data):
    """Identify all PAO/VPS pairs of a probe before sharing a native reference."""
    block, = re.findall(r'^[ \t]*<Definition\.of\.Atomic\.Species\b(.*?)'
                        r'^[ \t]*Definition\.of\.Atomic\.Species>',data,re.I|re.M|re.S)
    result={}
    for line in block.splitlines():
        fields=line.partition('#')[0].split()
        if not fields:
            continue
        _,basis,vps=fields
        for name in ['PAO/'+basis.split('-')[0]+'.pao','VPS/'+vps+'.vps']:
            if not re.fullmatch(r'(?:PAO|VPS)/[\w.+-]+',name):
                raise ValueError('unrecognized material filename')
            result[name]=digest(ROOT/'DFT_DATA19'/name)
    if not result:
        raise ValueError('empty species block')
    return result


def shared_fp64(directory, meta, expected=None):
    """Load a physics reference, never a timing observation, from a v7 archive."""
    source=json.loads((directory/'metadata.json').read_text())
    def environment(m):
        return {k:v for k,v in m['environment'].items() if not k.startswith('CUDA_MPS_')}
    for m in (source,meta):
        if (m['reference']!='fp64' or not m['single_reference'] or not m.get('materials') or
                m['candidate']!=m['baseline'] or m['baseline_libraries']!=m['candidate_libraries'] or
                m['case_environment']['fp64']!=dict(OPENMX_EIGEN_REFINE='0',OPENMX_CUSOLVER_EMULATION='0')):
            raise ValueError('need an identified native FP64 reference')
    if ('shared_fp64' in source or environment(source)!=environment(meta) or
            any(source[k]!=meta[k] for k in ('candidate','candidate_libraries','sha256',
                                             'materials','ranks','threads','launcher','limits'))):
        raise ValueError('different reference configuration')
    with gzip.open(directory/'runs.json.gz','rt') as stream:
        ref=json.load(stream)[0]
    with gzip.open(directory/'inputs.json.gz','rt') as stream:
        data=json.load(stream)['fp64']
    if (ref['label']!='fp64' or not ref['accepted'] or not ref['converged'] or ref.get('error')
            or ref['fp32_solve'] or ref['products'] or not ref['band_gpu'] or ref['mixing']!='rmm-diisk'
            or not ref['log_sha256'] or hashlib.sha256(data.encode()).hexdigest()!=ref['input_sha256']
            or (expected is not None and data!=expected)):
        raise ValueError('invalid archived FP64 reference')
    key=hashlib.sha256(json.dumps(ref,sort_keys=True,allow_nan=False).encode()).hexdigest()
    link=dict(session=directory.name,sha256=key)
    if expected is None and meta.get('shared_fp64')!=link:
        raise ValueError('changed FP64 reference')
    return ref,link


def detailed_output(path):
    text = path.read_text(errors='replace')
    first = re.findall(r'FP64 confirmation started at step (\d+)', text)
    records = re.findall(r'<adaptive_scf> inspect=([^\n]+)', text)
    result = dict(first=int(first[-1]) if first else None)
    if first:
        preliminary = re.findall(r'FP64 confirmation from SCF step (\d+)', text)
        if preliminary and preliminary != [first[-1]]:
            raise ValueError('inconsistent FP64 confirmation steps')
    for key in ('UH0', 'Utot'):
        values = re.findall(rf'^\s*{key}\s*=\s*(\S+)', text, re.M)
        if values:
            result[key] = float(values[-1])
    for key, name in [('Mixing_DM', 'mixing_s'), ('Diagonalization', 'diagonalization_s')]:
        values = re.findall(rf'^\s*{key}\s*=\s*\d+\s+\S+\s+\d+\s+(\S+)', text, re.M)
        if values:
            result[name] = float(values[-1])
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
    extra = getattr(args, 'first_round_extra', [])
    settings = {k: table[k].settings(calibration, args.scheme, args.path)
                for k in [*args.cases, *extra, args.reference]}
    trace_key = 'scf.Adaptive.Trace on\n'
    if getattr(args, 'trace', False):
        for k in [*args.cases, *extra]:
            if table[k].mode in ('fp64', 'baseline'):
                raise ValueError('the reference and baseline must remain uninstrumented')
            if trace_key not in settings[k]:
                settings[k] += trace_key
    trace = any(trace_key in value for value in settings.values())
    for k, value in settings.items():
        if 'scf.Adaptive.AutoPath ' in value:
            if not args.thresholds or not 0 < args.thresholds[0] < args.thresholds[1] < 1:
                raise ValueError('AutoPath requires --thresholds S1 S2, with 0 < S1 < S2 < 1')
            settings[k] += ''.join(f'scf.Adaptive.AutoPath.S{i} {s:.17g}\n'
                                   for i, s in enumerate(args.thresholds, 1))
        if getattr(args, 'extra_bands', 0) and k != args.reference:
            if trace_key not in value or args.extra_bands<0:
                raise ValueError('extra bands require traced cases')
            settings[k] += f'scf.Adaptive.ExtraBands {args.extra_bands}\n'
    profile = any('scf.Adaptive.Profile on' in value for value in settings.values())
    verify = getattr(args, 'verify_update', False)
    if verify:
        for k in [*args.cases, *extra]:
            if 'scf.Adaptive.VerifyUpdate on' not in settings[k]:
                settings[k] += 'scf.Adaptive.VerifyUpdate on\n'
    if getattr(args, 'count_products', False):
        for k in [*args.cases, *extra]:
            if table[k].mode not in ('baseline','fp64'):
                settings[k] += 'scf.Adaptive.CountProducts on\n'
    args.baseline, args.candidate = args.baseline.resolve(), args.candidate.resolve()
    args.output.mkdir(parents=True)
    (args.output / 'DFT_DATA19').symlink_to(ROOT / 'DFT_DATA19', target_is_directory=True)
    meta = dict(input=args.input.name, sha256=digest(args.input), baseline=digest(args.baseline),
                baseline_libraries=bundled_libraries(args.baseline),
                candidate_libraries=bundled_libraries(args.candidate),
                candidate=digest(args.candidate), calibration=digest(args.calibration) if args.calibration else None,
                cases=args.cases, first_round_extra=extra, ranks=args.ranks, threads=args.threads,
                command=sys.argv, settings=settings, verify_update=verify,
                reference=args.reference, single_reference=args.single_reference, trace=trace, profile=profile,
                seed=args.seed, warmup=args.warmup, repeats=args.repeats, limits=LIMIT,
                environment={k: v for k, v in os.environ.items()
                             if k.startswith(('OPENMX_', 'CUDA_MPS_', 'OMP_', 'UCX_'))})
    meta['input_overrides'] = {
        k: dict(history=table[k].history, every_pulay=table[k].every_pulay)
        for k in settings if table[k].history or table[k].every_pulay}
    meta['case_environment'] = {k: table[k].environment() for k in settings}
    if args.reference=='fp64':
        meta['case_environment']['fp64'] = dict(OPENMX_EIGEN_REFINE='0',OPENMX_CUSOLVER_EMULATION='0')
    meta['launcher']=dict(mpiexec=args.mpiexec,rank_prefix=args.rank_prefix,gpu=args.gpu)
    if args.compare_baseline:
        meta['compare_baseline']=True
        meta['executables']={k:'baseline' if table[k].mode in ('fp64','baseline') else 'candidate'
                             for k in settings}
    inputs = {k:'DATA.PATH ../DFT_DATA19\n'+table[k].input(data)+'\n'+text
              for k,text in settings.items()}
    ref = None
    if args.record_materials or args.fp64_from:
        meta['materials']=material_hashes(data)
    if args.fp64_from:
        expected=solver_input('fp64',inputs['fp64'],args.cpu)
        ref,meta['shared_fp64']=shared_fp64(args.fp64_from,meta,expected)
    (args.output / 'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    rng = random.Random(args.seed)
    rows = []
    for r in range(-args.warmup, args.repeats):
        order = list(args.cases)
        if r == 0:
            order.extend(extra)
        rng.shuffle(order)
        if r == -args.warmup and not args.fp64_from:
            order.insert(0, args.reference)
        elif not args.single_reference:
            order.insert(rng.randrange(len(order)+1), args.reference)
        for index, label in enumerate(order):
            case = table[label]
            overrides = case.environment()
            directory = args.output / f'{r:03d}-{label}'
            row = dict(round=r, index=index, label=label, accepted=False)
            start = time.monotonic()
            try:
                os.environ.update(overrides)
                result = launch(args, directory, case.mode, inputs[label])
                row.update(result, **detailed_output(directory/'log'))
                if label == args.reference and row['converged'] and (not ref or ref['round'] < 0 <= r):
                    ref = row
            except (ValueError, OSError, TimeoutError) as exc:
                row['error'] = str(exc)
                row['failed_elapsed_s'] = time.monotonic()-start
            finally:
                for key in overrides:
                    os.environ.pop(key, None)
            if (directory/'input.dat').is_file():
                row['input_sha256'] = digest(directory/'input.dat')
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
    parser.add_argument('--compare-baseline',action='store_true',
                        help='mark a separate cross-build comparison including the unmodified executable')
    parser.add_argument('--record-materials', action='store_true',
                        help='record PAO/VPS hashes for use as a shared FP64 reference')
    parser.add_argument('--fp64-from', type=Path, help='verified v7 archive for physics checks only')
    parser.add_argument('--trace', action='store_true', help='diagnostics only, never pool with timed runs')
    parser.add_argument('--extra-bands', type=int, default=0, help='trace-only thermal tail check')
    parser.add_argument('--verify-update', action='store_true', help='hash each mixed density, diagnostics only')
    parser.add_argument('--count-products', action='store_true', help='one OA count reduction after the SCF')
    parser.add_argument('--thresholds', nargs=2, type=float, metavar=('S1', 'S2'))
    parser.add_argument('--first-round-extra', nargs='+', default=[], choices=list(cases()),
                        help='one-off diagnostics randomized into the first post-warmup group')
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
    if args.fp64_from and (not args.single_reference or args.reference!='fp64' or not args.warmup):
        parser.error('--fp64-from requires a single FP64 reference and separate warmup')
    if args.compare_baseline and (args.reference!='fp64' or args.fp64_from or args.verify_update or
                                  not {'baseline','baseline9'}.intersection(args.cases) or
                                  not any(cases()[k].mode not in ('baseline','fp64') for k in args.cases)):
        parser.error('use one native FP64 control, a baseline and an experimental case')
    labels = args.cases + args.first_round_extra
    if len(set(labels)) != len(labels) or args.reference in labels:
        parser.error('duplicate case or reference')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
