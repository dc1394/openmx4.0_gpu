#!/usr/bin/env python3
"""Run a frozen set of SCF conditions in one isolated MPI / MPS startup."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

from benchmark_adaptive_scf import ROOT, LIMIT, bundled_libraries, digest, launch
from benchmark_scf_v3 import cases, detailed_output, material_hashes
from report_scf_v7 import keywords, stop_record, records


def metrics(norms, start):
    """PDF p.14. Use the actual indices even when a printed zero is omitted."""
    if not norms or any(not math.isfinite(x) or x < 0 for x in norms):
        raise ValueError('invalid NormRD history')
    hits = {f'N{p}': next((j for j, x in enumerate(norms, 1) if x <= 10.**-p), None)
            for p in (5, 6, 8)}
    xy = [(j, math.log10(x)) for j, x in enumerate(norms, 1) if j > start and x > 0]
    r = None
    if len(xy) >= 4:
        m = sum(j for j, y in xy)/len(xy)
        r = -math.fsum((j-m)*y for j, y in xy)/sum((j-m)**2 for j, y in xy)
    return dict(**hits, r=r, points=len(xy), final_norm=norms[-1])


def schedule(spec):
    rng = random.Random(spec['seed'])
    for phase in spec['rounds']:
        order = list(spec['cases'])
        rng.shuffle(order)
        for index, label in enumerate(order):
            yield phase, index, label


def modify(data, key, val):
    pat = r'^[ \t]*'+re.escape(key)+r'[ \t]+.*$'
    line = key+' '+str(val)
    data, n = re.subn(pat, line, data, flags=re.I | re.M)
    if n > 1:
        raise ValueError('duplicate '+key)
    return data if n else data.rstrip()+'\n'+line+'\n'


def prepare(data, config, phase, cpu):
    if (not re.search(r'^System\.Name\s+probe\s*$', data, re.I | re.M) or
            re.search(r'^\s*(DATA\.PATH|scf\.(adaptive\S*|eigen\.lib|fp32\.enable|gemmul8\.enable))\s',
                      data, re.I | re.M)):
        raise ValueError('expected a probe without precision or mixing overrides')
    case = cases()[config['base']]
    data = case.input(data)
    settings = dict(config.get('options', {}))
    if phase == 'diag':
        settings.update({'scf.criterion': '1e-14', 'scf.maxIter': 60})
    for key, val in settings.items():
        data = modify(data, key, val)
    data = 'DATA.PATH ../DFT_DATA19\n'+data+'\n'+case.settings([], 'raw2', 0)
    if config.get('fp64') and not cpu and not case.native:
        data += 'scf.fp32.enable off\nscf.gemmul8.enable off\n'
    if not cpu:
        data += 'scf.Adaptive.CountProducts on\n'
    env = (dict(OPENMX_EIGEN_REFINE='0', OPENMX_CUSOLVER_EMULATION='0')
           if cpu or config.get('fp64') else case.environment())
    return case.mode, data, env


def observe(directory, row):
    log = (directory/'log').read_text(errors='replace')
    kw = keywords((directory/'input.dat').read_text())
    norms = [float(x) for x in re.findall(r'<DFT> +NormRD += *(\S+)', log)]
    if len(norms) != row['steps']:
        raise ValueError('incomplete NormRD history')
    start = int(kw['scf.mixing.startpulay'])
    row.update(detailed_output(directory/'log'))
    row.update(stop_record(log, row))
    row.update(metrics(norms, start))
    row.update(history=int(kw['scf.mixing.history']), start=start,
               F=row['steps']+1-row['first'] if row['first'] else 0,
               products=list(records(log, r'<scf_products> ')))
    row['M'] = row['steps']-row['F']


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=1)+'\n')
    tmp.replace(path)


def run(args):
    spec = json.loads(args.spec.read_text())
    args.cpu = bool(spec.get('cpu'))
    args.ranks = spec['ranks']
    args.threads = spec.get('threads', 2)
    args.gpu = None if args.cpu else 0
    args.candidate = args.baseline = args.binary.resolve()
    if any(k in os.environ for k in ('OPENMX_EIGEN_REFINE', 'OPENMX_CUSOLVER_EMULATION',
                                      'OPENMX_EIGEN_REFINE_PRODUCTS', 'LD_PRELOAD')):
        raise ValueError('unspecified precision override')
    if not args.cpu and not os.environ.get('CUDA_MPS_PIPE_DIRECTORY'):
        raise ValueError('expected a private MPS startup')
    if spec.get('small') and not args.cpu:
        os.environ.update(OPENMX_BAND_GPU_SWITCH_NUM='1', OPENMX_BAND_NONCOL_GPU_SWITCH_NUM='1')
    cap = spec.get('concurrent_k')
    if cap is not None:
        if args.cpu or not isinstance(cap, int) or cap < 1:
            raise ValueError('expected a positive GPU concurrency limit')
        os.environ['OPENMX_BAND_GPU_MAX_CONCURRENT_K'] = str(cap)
    elif 'OPENMX_BAND_GPU_MAX_CONCURRENT_K' in os.environ:
        raise ValueError('unregistered GPU concurrency limit')
    data = args.input.read_text()
    if args.input.stem != spec['system'] or digest(args.input) != spec['sha256']:
        raise ValueError('input changed')
    schedule_list = list(schedule(spec))
    meta = dict(spec=spec, spec_sha256=digest(args.spec), order=schedule_list, command=sys.argv,
                binary=digest(args.candidate), libraries=bundled_libraries(args.candidate),
                limits=LIMIT, materials=material_hashes(data),
                environment={k:v for k,v in os.environ.items() if k.startswith(
                    ('CUDA_MPS_', 'OPENMX_', 'OMP_', 'UCX_', 'OPENBLAS_', 'MKL_', 'SCF_SPLIT_HOST'))})
    args.output.mkdir(parents=True)
    (args.output/'DFT_DATA19').symlink_to(ROOT/'DFT_DATA19', target_is_directory=True)
    save(args.output/'metadata.json', meta)
    rows = []
    for phase, index, label in schedule_list:
        directory = args.output/f'{phase}-{label}'
        mode, text, env = prepare(data, spec['cases'][label], phase, args.cpu)
        row = dict(phase=phase, index=index, label=label, env=env)
        start = time.monotonic()
        try:
            os.environ.update(env)
            row.update(launch(args, directory, mode, text))
            observe(directory, row)
        except (OSError, ValueError, TimeoutError) as exc:
            row.update(error=str(exc), elapsed=time.monotonic()-start)
        finally:
            for key in env:
                os.environ.pop(key, None)
        for name in ('input.dat', 'log', 'probe.out'):
            if (directory/name).exists():
                row[name+'_sha256'] = digest(directory/name)
        rows.append(row)
        save(args.output/'runs.json', rows)
        print(args.spec.stem, phase, label,
              *[row.get(k) for k in ('steps','F','N6','N8','r','wall_s','converged')],
              row.get('error',''), flush=True)
        if 'error' in row:
            return 1
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('spec', 'input', 'binary', 'output'):
        p.add_argument(k, type=Path)
    p.add_argument('--mpiexec', default='mpirun --bind-to none')
    p.add_argument('--rank-prefix', default='')
    p.add_argument('--timeout', type=int, default=3600)
    raise SystemExit(run(p.parse_args()))
