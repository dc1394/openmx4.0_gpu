#!/usr/bin/env python3
"""Rebuild portable SCF evidence from raw v10 logs, checking the executed path."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re

from benchmark_adaptive_scf import LIMIT, digest, parse, solver_input
from benchmark_scf_v3 import material_hashes
from benchmark_scf_v10 import observe, prepare, schedule
from inputs_scf_v10 import geometry
from plan_scf_v10 import get_rows
from report_scf_v7 import (autopath_evidence, density_digest, fft_grid, keywords, pack,
                           trajectory, unpack, write_csv)


def read_json(path):
    return json.loads(path.read_text())


def memory_report(log):
    """The bridge warns at most once per rank and scalar type, not per GEMM."""
    warnings = re.findall(r'GEMMul8 workspace fallback by ([^;\n]+); need ([\d.]+) MiB, '
                          r'CUDA free ([\d.]+) MiB / total ([\d.]+) MiB, reserve ([\d.]+) MiB',log)
    plans = re.findall(r'<(Band_DFT_Col|Set_Hamiltonian)> GPU device \d+: [^\n]*?'
                       r'GPU concurrency=(\d+), [^\n]*?free=([\d.]+) GiB',log)
    result = dict(workspace_warnings=log.count('GEMMul8 workspace fallback by '),
                  fallback_reason=' / '.join(sorted({x[0] for x in warnings})),
                  min_fallback_free_MiB=min((float(x[2]) for x in warnings),default=None),
                  requested_MiB=max((float(x[1]) for x in warnings),default=None))
    for name, key in [('Band_DFT_Col','band'),('Set_Hamiltonian','hamiltonian')]:
        entries = [x for x in plans if x[0]==name]
        result[key+'_concurrency'] = ','.join(sorted({x[1] for x in entries}))
        result[key+'_min_plan_free_GiB'] = min((float(x[2]) for x in entries),default=None)
    return result


def control_spectrum(text, electrons, kelvin, volume):
    """Final occupations of the nonmagnetic 2x2x2 controls, all k weights equal."""
    # The gap here is the separation of the last filled and first empty
    # bands at integer filling on the sampled mesh, not an experimental gap.
    section=text.split('Eigenvalues (Hartree) of SCF KS-eq.')[-1]
    mu=float(re.search(r'Chemical Potential \(Hartree\)\s*=\s*(\S+)',section)[1])
    ev=27.2113845
    kt_ev=0.00008617251324*kelvin
    beta=ev/kt_ev
    kpoints=[]
    for kloop in section.split('kloop=')[1:]:
        levels=re.findall(r'^ +(\d+) +([-\d.]+) +([-\d.]+) *$',kloop,re.M)
        if not levels or any(int(i)!=j or up!=down for j,(i,up,down) in enumerate(levels,1)):
            raise ValueError('expected contiguous nonmagnetic eigenvalues')
        kpoints.append([float(up) for _,up,down in levels])
    n=electrons//2
    if (electrons!=2*n or len(kpoints)!=8 or len(set(map(len,kpoints)))!=1 or
            not 0<n<len(kpoints[0])):
        raise ValueError('invalid 2x2x2 control spectrum')
    gap=min(k[n] for k in kpoints)-max(k[n-1] for k in kpoints)
    f=[1/(1+math.exp(max(-60,min(60,(e-mu)*beta)))) for k in kpoints for e in k]
    factor=2/len(kpoints)
    charge=factor*math.fsum(f)
    if abs(charge-electrons)>1.e-8:
        raise ValueError('Fermi sum disagrees with the number of electrons')
    dn=beta*factor*math.fsum(x*(1-x) for x in f)
    return dict(printed_bands=len(kpoints[0]),electrons=charge,mu=mu,
                gap_meV=1000*gap*ev,kT_meV=1000*kt_ev,derivative=dn,final_k2=4*math.pi*dn/volume)


def controls(work,root):
    """Post hoc control check. Never use final levels in the initial gate."""
    rows=[]
    systems=('Si64k2','Ge64k2T600','MgO64k2T600')
    for name in systems:
        geom=geometry((root/'inputs'/(name+'.dat')).read_text())
        prefix='Sweep-' if name==systems[0] else 'Blind-'
        for tag in (prefix+name,'Ref1-'+name):
            archive=root/'sessions'/(tag+'.json.gz')
            if not archive.exists():
                continue
            for row in unpack(archive)['rows']:
                if row['job'] not in ('t1-A','t1-Rule','ref-Strict') or not row['converged']:
                    continue
                p=work/'runs'/tag/row['job']/'probe.out'
                if (digest(p)!=row['probe.out_sha256'] or row['spin']!='off' or
                        row['kgrid'].split()!=['2','2','2']):
                    raise ValueError(f'{tag}: unexpected control settings')
                a=control_spectrum(p.read_text(),geom['electrons'],row['kelvin'],geom['volume'])
                first=row.get('screening',{}).get('thermal')
                rows.append(dict(system=name,session=tag,job=row['job'],sha256=digest(p),**a,
                                 free_k2=geom['free_k2'],first_k2=first,
                                 first_ratio=float(first)/geom['free_k2'] if first else None,
                                 final_ratio=a['final_k2']/geom['free_k2']))
    if rows:
        write_csv(root/'control-spectra.csv',rows)


def rank_records(directory, n, env):
    files = list(directory.glob('binding.*'))
    if not files:
        return []
    if len(files)!=n:
        raise ValueError(f'{directory}: missing rank records')
    expected = [env.get('OPENMX_EIGEN_REFINE','auto'), env.get('OPENMX_CUSOLVER_EMULATION','auto'),
                env.get('OPENMX_EIGEN_REFINE_PRODUCTS','default')]
    result = []
    used = set()
    for i in range(n):
        record = (directory/f'binding.{i}').read_text().split()
        cpus = set(map(int, record[1].split(',')))
        if (int(record[0])!=i or record[2:4]!=['2','1'] or record[4:7]!=expected or
                len(cpus)!=2 or used.intersection(cpus)):
            raise ValueError(f'{directory}: inconsistent rank settings on {i}')
        used.update(cpus)
        result.append(record)
    return result


def check_screening(row, opts, source, *, describe=geometry):
    """Audit the frozen gate independently from the reported selected flag."""
    s = row.get('screening')
    if not s:
        if opts.get('scf.adaptive.screening.rule')=='on':
            raise ValueError('missing rule decision')
        return
    if row['pulay'] or row.get('votes') or int(s['votes']):
        raise ValueError('response fit or repeated votes in screening-only mode')
    if int(s['rule']):
        # DNA does not have a simple registered species list. Check its
        # thermal criterion and vote count even when S_FE is not reconstructed.
        if row['system']!='DNA':
            geom = describe(source)
            for k in ('S_FE','min_g2','free_k2'):
                if not math.isclose(float(s[k]),geom[k],rel_tol=1e-7,abs_tol=1e-10):
                    raise ValueError(f'{row["system"]}: inconsistent {k} {s[k]} vs {geom[k]}')
        wanted = float(s['thermal'])>=.1*float(s['free_k2']) and float(s['S_FE'])>=.80
        selected = bool(int(s['selected']))
        once = not selected or opts.get('scf.adaptive.screening.freeelectron')=='on' or (
            float(opts.get('scf.adaptive.screening.fixed','0'))>0)
        if (wanted != selected or int(s['decided'])!=1 or int(s['grid_minima'])!=1 or
                (not selected and int(s['applied'])) or (selected and not int(s['applied'])) or
                (once and int(s['evaluations'])!=1)):
            raise ValueError(f'inconsistent one-shot evidence: {s}')
    elif any(int(s[k]) for k in ('grid_minima','decided','votes')):
        raise ValueError('extra communication on the manual path')
    if 'scf.adaptive.screening.fixed' in opts and int(s['applied']):
        k2 = float(opts['scf.adaptive.screening.fixed'])*float(opts.get('scf.adaptive.screening.scale',1))
        cap = float(opts.get('scf.adaptive.screening.cap',0))
        expected = min(k2,cap) if cap else k2
        if not math.isclose(float(s['last_k2']),expected,rel_tol=1.e-12):
            raise ValueError('fixed strength does not match the input')


def extract(folder, spec, row, source, session, *, audit=check_screening):
    job = row['phase']+'-'+row['label']
    directory = folder/job
    for name in ('log','input.dat','probe.out'):
        if digest(directory/name)!=row[name+'_sha256']:
            raise ValueError(f'{directory}: {name} changed')
    cpu = spec.get('cpu', False)
    config = spec['cases'][row['label']]
    mode, data, env = prepare(source, config, row['phase'], cpu)
    text = (directory/'input.dat').read_text()
    if env!=row['env'] or text!=solver_input(mode,data,cpu):
        raise ValueError(f'{directory}: wrong input or requested environment')
    opts = keywords(text)
    echo = keywords((directory/'probe.out').read_text(errors='replace'))
    for k,v in opts.items():
        if echo.get(k)!=v:
            raise ValueError(f'{directory}: changed input echo for {k}')
    log = (directory/'log').read_text(errors='replace')
    check = json.loads(json.dumps(parse(directory)))
    observe(directory, check)
    for name,value in check.items():
        if row.get(name)!=value:
            raise ValueError(f'{directory}: inconsistent measurement: {name}')
    if 'UH0' not in row or abs(row['Utot']-row['energy'])>1.e-10:
        raise ValueError(f'{directory}: unexpected energy adjustment')
    names = r'OPENMX_(?:EIGEN_REFINE(?:_PRODUCTS)?|CUSOLVER_EMULATION)'
    actual = dict(re.findall(r'^ +('+names+r')=(\d+)',log,re.M))
    bindings = rank_records(directory,spec['ranks'],env)
    if not cpu and any(actual.get(k)!=v for k,v in env.items()):
        raise ValueError(f'{directory}: inconsistent precision environment {actual}')
    if not cpu and not bindings and not session.startswith(('Hist-', 'Tune-')):
        raise ValueError(f'{directory}: no rank evidence')
    count = row['steps']
    traced = opts.get('scf.adaptive.trace')=='on'
    steps = trajectory(log,count,traced)
    gpu = bool(re.search(r'<Band> +Solving the eigenvalue problem \(GPU-accelerated\)',log))
    fp32 = '<eigen_refine_gpu> FP32 full solve' in log
    native = not cpu and env.get('OPENMX_EIGEN_REFINE')=='0'
    if cpu:
        if (opts['scf.eigen.lib']!='elpa2' or row['products'] or row['peak_device_MiB'] is not None or
                gpu or not bindings):
            raise ValueError('unexpected CPU execution path')
        totals = {}
    else:
        totals, = row['products']
        totals = {k:int(v) for k,v in totals.items()}
        if opts['scf.eigen.lib']!='gpusolver' or totals.get('seven',0) and env.get('OPENMX_EIGEN_REFINE_PRODUCTS')=='5':
            raise ValueError('unexpected solver or products')
    if cpu or native:
        if (any(opts[k]!='off' for k in ('scf.fp32.enable','scf.gemmul8.enable')) or
                any(totals.values()) or row['F'] or fp32 or row.get('solves') or
                'scf.fp32.enable=on' in log):
            raise ValueError(f'{directory}: unexpected refinement on native path')
    precision = 'Cpu' if cpu else 'Native' if native else 'Mixed'
    evidence = autopath_evidence(log,steps,opts)
    # Retiring an automatic mixing policy and falling back from GEMMul8
    # are unrelated. Preserve both reasons even when they occur together.
    if 'fallback_reason' in evidence:
        evidence['autopath_reason'] = evidence.pop('fallback_reason')
    row.update(evidence)
    row.update(memory_report(log))
    permits = re.findall(r'<scf_confirm> mixed_step=(\d+) permit_first=(\d+) before=(\S+) after=(\S+)', log)
    if permits:
        (index, enabled, before, after), = permits
        if (opts.get('scf.adaptive.confirmresidual')!='on' or int(index)!=row['M'] or
                (int(enabled) and max(float(before),float(after))>=(100*row['criterion'])**2)):
            raise ValueError('confirmation safeguard was not respected')
        row.update(permit_first=int(enabled), guard_before=float(before), guard_after=float(after))
    row.update(session=session, system=spec['system'], job=job, ranks=spec['ranks'],
               precision=precision, case=config['base'], band_gpu=gpu, fp32_solve=fp32,
               fft='x'.join(map(str,fft_grid(log))), controller=opts.get('scf.adaptive','off'),
               interval=int(opts['scf.mixing.everypulay']), traced=traced,
               mixing_type=opts['scf.mixing.type'], spin=opts['scf.spinpolarization'],
               kgrid=opts['scf.kgrid'], kelvin=float(opts['scf.electronictemperature']),
               rank_proof=len(bindings), rank_settings=bindings,
               density_sha256=density_digest(directory, spec['ranks']),
               product_totals=totals)
    if not cpu and (not gpu or not native and not totals['five'] and not totals['seven']):
        row['out_of_scope'] = True
    if row['mixing_type']!='rmm-diisk':
        raise ValueError(f'{directory}: not DIISK')
    audit(row,opts,source)
    if traced:
        for step in steps:
            if 'spin_norm' in step:
                charge, magnetic, total = (float(step['spin_norm'][k]) for k in ('charge','magnetic','total'))
                if not math.isclose(math.hypot(charge,magnetic),total,rel_tol=1.e-8,abs_tol=1.e-16):
                    raise ValueError('spin components do not reproduce the total residual')
    return steps


def harvest(work, root, tag, source_dir=None, *, audit=check_screening, extra=None):
    source_dir = source_dir or work/'inputs'
    folder = work/'runs'/tag
    meta = read_json(folder/'metadata.json')
    rows = get_rows(work/'runs',tag)
    spec = meta['spec']
    source_file = source_dir/(spec['system']+'.dat')
    source = source_file.read_text()
    schema = root/'specs'/(tag+'.json')
    if (digest(source_file)!=spec['sha256'] or material_hashes(source)!=meta['materials'] or
            read_json(schema)!=spec or digest(schema)!=meta['spec_sha256'] or meta['limits']!=LIMIT or
            list(map(list,schedule(spec)))!=meta['order']):
        raise ValueError(f'{tag}: configuration drift')
    if not spec.get('cpu') and 'CUDA_MPS_PIPE_DIRECTORY' not in meta['environment']:
        raise ValueError('missing MPS startup')
    timelines = {}
    for row in rows:
        timeline = extract(folder, spec, row, source, tag, audit=audit)
        if extra is not None:
            extra(folder/row['job'], row, timeline)
        timelines[row['job']] = timeline
    dest = root/'sessions'
    dest.mkdir(exist_ok=True)
    # Keep the invocation parameters but avoid storing machine-specific absolute paths.
    meta.pop('command',None)
    for k in ('CUDA_MPS_PIPE_DIRECTORY','CUDA_MPS_LOG_DIRECTORY'):
        if k in meta['environment']:
            path = Path(meta['environment'][k])
            meta['environment'][k] = path.parent.name if k.endswith('PIPE_DIRECTORY') else path.name
    target = dest/(tag+'.json.gz')
    result = dict(meta=meta, rows=rows, timelines=timelines)
    if target.is_file() and unpack(target)!=result:
        raise ValueError(f'{target}: archive changed')
    pack(target,result)
    return len(rows)


def timetable(work, root):
    """Separate the wall-clock overlap audit from per-process measured time."""
    records=[]
    jst=timezone(timedelta(hours=9))
    for archive in sorted((root/'sessions').glob('*.json.gz')):
        tag=archive.name.split('.')[0]
        folder=work/'runs'/tag
        meta=read_json(folder/'metadata.json')
        s=meta['spec']
        cpu=bool(s.get('cpu'))
        split=meta['environment'].get('SCF_SPLIT_HOST')=='1'
        value=s['ranks']
        if cpu:
            cores=set(range(8,16))
        elif value==18 or value==8 and split:
            cores=set(range(value))
        else:
            cores=set(range(2*value))
        t0,t1=((folder/f).stat().st_mtime for f in ('metadata.json','runs.json'))
        records.append(dict(tag=tag,device='CPU' if cpu else 'GPU',ranks=value,cores=cores,
                            split=split,begin=t0,end=t1))
    output=[]
    for row in sorted(records,key=lambda r:r['begin']):
        simultaneous=[]
        seconds=0.
        for pair in records:
            if row==pair:
                continue
            overlap=min(row['end'],pair['end'])-max(row['begin'],pair['begin'])
            if overlap>0:
                if row['device']==pair['device'] or row['cores'].intersection(pair['cores']):
                    raise ValueError(f"resource conflict: {row['tag']} and {pair['tag']}")
                simultaneous.append(pair['tag'])
                seconds+=overlap
        event=dict(row)
        event['cores']=','.join(map(str,sorted(row['cores'])))
        for field in ('begin','end'):
            event[field]=datetime.fromtimestamp(row[field],jst).isoformat(timespec='seconds')
        output.append(dict(**event,overlap_s=round(seconds,2),other=' '.join(simultaneous)))
    write_csv(root/'timetable.csv',output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('tags',nargs='*')
    args=p.parse_args()
    for tag in args.tags or sorted(t.name for t in (args.work/'runs').iterdir()):
        print(tag,harvest(args.work,args.root,tag),flush=True)
    timetable(args.work,args.root)
    controls(args.work,args.root)


if __name__=='__main__':
    main()
