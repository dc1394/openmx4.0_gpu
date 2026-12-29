#!/usr/bin/env python3
"""Archive separate-launch FePt checks and single-process NC regression runs."""
import argparse
import math
from pathlib import Path
import re

from benchmark_adaptive_scf import digest, differences
from nc_check_v13 import compare
from nc_scf_v13 import history
from report_scf_v10 import dump, manifest
from report_scf_v13 import acceptable
from report_scf_v7 import pack, records, stop_record, unpack, write_csv


def stage_evidence(log, ranks, electrons, mode='F'):
    """Separate a verified density transfer from a later NC iteration limit.

    An unsuccessful staged invocation returns a nonzero MPI exit code. Its
    diagnostic record must survive without promoting that run to a solution.
    """
    events=list(records(log,'<nc_stage> '))
    result=dict(events=events,transfer_ok=False,completed=False)
    if len(events)!=6:
        return result
    setup,pre,done,restore,nc,stop=events
    gen=setup.get('generation')
    source='memory' if mode.startswith('M') else 'file'
    if (not gen or setup.get('transfer')!=source or setup.get('density_only')!=str(int(mode.endswith('fast')))
            or any(t.get('generation')!=gen or t.get('source')!=source for t in (pre,restore,nc))
            or pre.get('phase')!='collinear' or pre.get('status')!='ok' or pre.get('saved')!='1'
            or pre.get('converged')!='1' or done.get('phase')!='collinear' or done.get('finished')!='1'
            or not pre.get('grid') or pre['grid']!=nc.get('grid')
            or any(t.get('ranks')!=str(ranks) for t in (pre,nc))
            or restore.get('restored')!='1' or restore.get('B2D')!='1'
            or nc.get('phase')!='nc' or nc.get('read')!='1' or stop.get('phase')!='nc'):
        return result
    try:
        if (not float(pre['moment'])>0 or not math.isfinite(float(pre['moment'])) or
                any(not abs(float(t[k])-electrons)<=1.e-5
                    for t in (pre,nc) for k in ('electrons','target'))):
            return result
        before,after=log.rsplit('Welcome to OpenMX',1)
        for key,chunk,event in [('pre',before,pre),('nc',after,nc)]:
            scf=history(chunk)
            if (scf['steps']!=int(event['iterations']) or
                    event['converged']!=str(int(scf['converged']))):
                return result
            result[key]=dict(scf,**stop_record(chunk,scf))
    except (KeyError,ValueError,IndexError):
        return result
    file_read='The collinear charge density is read' in after
    found='Found restart files' in after
    result['transfer_ok']=(file_read==found==(source=='file') and 'Could not find restart' not in after)
    result['completed']=(result['transfer_ok'] and stop.get('finished')=='1' and
                         nc.get('status')=='ok' and result['nc']['converged'])
    return result


def check_chain(root, path):
    info=unpack(path)
    cases=info['runs']
    rows=[]
    if any('failure' in trial for trial in cases.values()):
        raise ValueError('failed chain regression')
    for mode,ref in [('D',None),('C6',None),('D-D','D'),('F-D','D'),('M-D','D'),
                     ('F','C6'),('M','C6'),('Ffast','C6'),('Mfast','C6')]:
        trial=cases[mode]
        nc=trial['nc']
        props=nc['properties']
        if not nc['converged'] or not props['converged'] or props['steps']!=nc['steps']:
            raise ValueError('missing full NC convergence')
        if ref and compare(nc,cases[ref]['nc'])!=trial['error']:
            raise ValueError('changed solution')
        if ref=='C6' and (trial['pre']['norms']!=cases['C6']['pre']['norms'] or
                          (mode.startswith('F') and trial['files']!=cases['C6']['pre']['files'])):
            raise ValueError('pre-stage changed')
        axis=nc['axis']
        rows.append(dict(mode=mode,control=ref,pre=trial.get('pre',{}).get('steps'),
                         nc=nc['steps'],N6=nc['N6'],energy_Ha=props['energy'],
                         electrons=props['electrons'],eta=axis['eta'],gate=axis['spin_gate'],
                         max_difference=max((x for x in trial.get('error',{}).values()
                                             if x is not None),default=None),
                         slab_signatures=len(nc['slabs'])*4))
    write_csv(root/(path.name.removesuffix('.json.gz')+'.csv'), rows)


def archive(root, work):
    if not work:
        return
    for path in sorted((work/'nc').glob('FePt-*/result.json.gz')):
        r=unpack(path)
        if path.parent.name!=r['tag'] or r['system']!='FePt':
            raise ValueError('invalid FePt identifier')
        if any(digest(path.parent/k)!=sha for k,sha in r['logs'].items()):
            raise ValueError('changed raw output')
        if any((path.parent/k).read_text()!=txt for k,txt in r['inputs'].items()):
            raise ValueError('changed input')
        r['bindings']=[(path.parent/f'binding.{i}').read_text().split() for i in range(r['ranks'])
                       if (path.parent/f'binding.{i}').exists()]
        if r['mode'].startswith(('F','M')) and 'log' in r['logs']:
            text=(path.parent/'log').read_text(errors='replace')
            r['stage_check']=stage_evidence(text,r['ranks'],64,r['mode'])
            r['staged_files']={re.sub(r'^[^.]+','pre',f.name):digest(f)
                               for f in path.parent.glob('ncpre*_rst/*.crst[01]_*_0')}
            if r.get('success'):
                for name,grid in [('collinear.dat',9 if r['mode']=='F9' else 17),('noncollinear.dat',17)]:
                    text,=[s for k,s in r['expanded'].items() if Path(k).name==name]
                    kgrid,=re.findall(r'^\s*scf\.kgrid\s+(\d+\s+\d+\s+\d+)\s*$',text,re.I|re.M)
                    if list(map(int,kgrid.split()))!=[grid]*3:
                        raise ValueError('FePt k-point grid mismatch')
                expected=0 if r['mode'].startswith('M') else 2*r['ranks']
                if len(r['staged_files'])!=expected:
                    raise ValueError('unexpected staged checkpoint count')
        if 'scf' in r:
            text=(path.parent/'log').read_text(errors='replace').rsplit('Welcome to OpenMX',1)[-1]
            r['stop']=stop_record(text,r['scf'])
            r['read_required']=r['mode'].startswith(('C','F')) or r['mode']=='K2S'
            r['read_verified']=('The collinear charge density is read' in text and
                                'Found restart files' in text and 'Could not find restart' not in text)
            r['gpu_solve_count']=text.count('Solving the eigenvalue problem (GPU-accelerated)')
            r['slabs']=sorted(records(text,'<nc_slab> '),key=lambda x:(int(x['step']),int(x['owner'])))
        pauses=work/'nc-pauses'
        r['control_events']=[] if not pauses.exists() else [
            s for s in pauses.read_text().splitlines() if s.split()[1]==r['tag']]
        r['timing_eligible']=False
        pack(root/(r['tag']+'.json.gz'),r)


def same_binary(control, stage):
    """Audit the FePt F replay against the additional C6 on identical cores."""
    if (control['mode']!='C6' or stage['mode'] not in ('F','F9','Ffast','M','Mfast') or not control['soc'] or
            any(control[k]!=stage[k] for k in ('executable','libraries','materials','ranks','threads',
                                               'bindings','soc','cpu'))):
        raise ValueError('unmatched F and C6 controls')
    if not (control['success'] and stage['success'] and stage['stage_check']['completed']):
        return dict(complete=False)
    n=control['ranks']
    keys=[(i,r) for i in range(4) for r in range(n)]
    for data in (control,stage):
        if ([(int(s['step']),int(s['owner'])) for s in data['slabs']]!=keys or
                any(s['valid']!='1' or not re.fullmatch(r'[0-9a-f]{16}(,[0-9a-f]{16}){3}',s['hash'])
                    for s in data['slabs'])):
            raise ValueError('incomplete FePt grid record')
    files=control['pre']['files']
    delta=differences(control['properties'],stage['properties'])
    def difference(phase,key):
        a,b=control[phase][key],stage[phase][key]
        return max(abs(x-y) for x,y in zip(a,b)) if len(a)==len(b) else None
    checkpoint=(None if stage['mode'].startswith('M') else len(files)==2*n and files==stage['staged_files'])
    return dict(complete=True,ranks=n,checkpoint_count=len(stage['staged_files']),signatures=4*len(keys),
                matched_checkpoint=checkpoint,
                matched_grid=control['slabs']==stage['slabs'],physical_delta=delta,
                matched_initial=control['initial']==stage['initial'],
                matched_density=control['densities']==stage['densities'],
                pre_steps=[r['pre']['steps'] for r in (control,stage)],
                nc_steps=[r['scf']['steps'] for r in (control,stage)],
                pre_norm=difference('pre','norms'),pre_band=difference('pre','band'),
                nc_norm=difference('scf','norms'),nc_band=difference('scf','band'))


def fept(root):
    rows=[]
    for path in sorted(root.glob('FePt-*.json.gz')):
        r=unpack(path)
        evidence=r.get('stage_check',{})
        nc=r.get('scf',evidence.get('nc',{}))
        pre=r.get('pre',evidence.get('pre',{}))
        props=r.get('properties',{})
        updates=r.get('densities',[])
        density=len(updates)==3 and len(set(map(tuple,updates)))==3 and all(
            math.isfinite(y) for x in updates for y in x)
        # A completed restart and multiple density updates can be observed
        # even when the NC self-consistency test eventually reaches its cap.
        transferred=(r.get('read_verified')==r.get('read_required') and
                     (not r.get('read_required') or pre.get('converged',False)))
        functional=bool(density and transferred and len(r.get('initial',[]))==4 and r.get('scf')
                        and r.get('main_code')==0 and abs(props.get('electrons',0.)-64.)<=1e-5
                        and (not r['mode'].startswith(('F','M')) or evidence.get('completed')))
        ok=bool(functional and r['success'] and nc.get('converged'))
        stop=r.get('stop',evidence.get('nc',{}))
        row=dict(tag=r['tag'],mode=r['mode'],soc=r['soc'],functional_ok=functional,
                 pinned_cores=' '.join(b[1] for b in r.get('bindings',[])),
                 stage_transfer=evidence.get('transfer_ok'),stage_completed=evidence.get('completed'),
                 read_required=r.get('read_required'),read_verified=r.get('read_verified'),
                 gpu_solves=r.get('gpu_solve_count'),solution_ok=ok,
                 stage_steps=pre.get('steps'),nc_steps=nc.get('steps'),N6=nc.get('N6'),
                 pre_last=pre['norms'][-1] if pre else None,
                 first=nc['norms'][0] if nc else None,minimum=min(nc['norms']) if nc else None,
                 final=stop.get('last_residual'),delta_Uele=stop.get('last_delta_Uele'),
                 updated=density,converged=nc.get('converged'),stop=r.get('reason','converged'),
                 electrons=props.get('electrons'),energy_Ha=props.get('energy'))
        other=root/('FePt-D-'+('on' if r['soc'] else 'off')+'.json.gz')
        if props and other.exists() and r['mode']!='D':
            control=unpack(other)
            if ok and control['success']:
                row.update({'delta_'+k:v for k,v in differences(props,control['properties']).items()})
        rows.append(row)
    if rows:
        write_csv(root/'fept-functional.csv',rows)
    control=root/'FePt-C6-on-pcf.json.gz'
    for mode in ('F','F9','Ffast','M','Mfast'):
        staged=root/f'FePt-{mode}-on.json.gz'
        if control.exists() and staged.exists():
            dump(root/f'FePt-{mode}-vs-C6.json',same_binary(unpack(control),unpack(staged)))


def grid_controls(path):
    """Repeated identical Fe2 inputs with independent launches and no predecessor."""
    info=unpack(path)
    runs=info['runs']
    if (not info['gpu'] or len(runs)!=12 or
            any(t['inputs']!=runs['default-1']['inputs'] for t in runs.values())):
        raise ValueError('different direct inputs or incomplete grid controls')
    rows=[]
    for key in ('default','hostH','hostD','hostHD'):
        ref=runs[key+'-1']['nc']
        for i in (1,2,3):
            run=runs[f'{key}-{i}']
            a=run['nc']
            if 'failure' in run or run['gpu_solves']!=a['steps'] or not a['converged']:
                raise ValueError('incomplete or non-GPU solve')
            steps=[int(t['step']) for t,u in zip(a['slabs'],ref['slabs'],strict=True) if t!=u]
            delta=differences(a['properties'],ref['properties'])
            rows.append(dict(case=key,repeat=i,steps=a['steps'],initial_equal=a['initial']==ref['initial'],
                             first_changed_grid=min(steps,default=None),changed_records=len(steps),
                             norms_equal=a['norms']==ref['norms'],band_equal=a['band']==ref['band'],
                             **{'delta_'+k:v for k,v in delta.items()}))
    write_csv(path.with_name(path.name.removesuffix('.json.gz')+'.csv'),rows)


def assembly_controls(root, binary, pairs=False, native=False):
    """Keep strict failures and physical agreement as independent observations."""
    hashes=manifest(root.parent/'launch'/f'binaries-{binary}.sha256')
    base='bin/'+binary+'/'
    runs={}
    rows=[]
    if native:
        variants=[('native',{})]
    elif pairs:
        variants=[('auto',{}),('pairs',{'SCF_TEST_V13_OTF_PAIRS':'1'})]
    else:
        variants=[('unordered',{}),('ordered',{}),('hostd',{'OPENMX_DENSITY_GRID_GPU':'0'}),
                  ('csr',{'OPENMX_DENSITY_GRID_GPU_LOCAL':'2'}),('profile',{})]
    baseline=variants[0][0]
    for key,extra in variants:
        path=root/f'gpu-{binary}-{key}.json.gz'
        ordered=key not in ('unordered','native')
        expected={'SCF_TEST_V13_ORDERED':'1'} if ordered else {}
        profile=key not in ('ordered','unordered')
        if profile:
            options=[root/f'gpu-{binary}-{key}-{kind}.json.gz' for kind in ('fe2','chain')]
            found=[p for p in options if p.is_file()]
            if not found:
                continue
            path,=found
            expected.update(extra,OPENMX_BAND_PROFILE='1')
        info=unpack(path)
        if (info['assembly_env']!=expected or not info['gpu'] or info['ranks']!=2 or
                info['binary']!=hashes[base+'openmx'] or info['chain']!=hashes[base+'openmx_nc_chain']):
            raise ValueError('different GPU assembly controls')
        cases=runs[key]=info['runs']
        modes=('D','D-D','C6','F','M','Ffast','Mfast','F-D','M-D')
        if set(cases)!=set(modes):
            raise ValueError('incomplete GPU assembly controls')
        for mode in modes:
            item=cases[mode]
            counterpart=runs[baseline][mode]
            if item['inputs']!=counterpart['inputs'] or any(item['exit_codes'].values()):
                raise ValueError('changed assembly input or failed MPI job')
            logs=item.get('ordered',{})
            widths={int(t['width']) for entries in logs.values() for t in entries if int(t['entries'])>0}
            required={3} if mode in ('D','D-D') else {3,7}
            if (widths!=(required if ordered else set()) or (ordered and set(logs)!=set(item['logs']))):
                raise ValueError('missing GPU assembly record for '+mode)
            profiles=item.get('grid_profile',{})
            if profile and set(profiles)!=set(item['logs']):
                raise ValueError('missing grid profile for '+mode)
            paths=[v for sample in profiles.values() for _,v in sample['density']]
            otf=sum(len(t['otf']) for t in profiles.values())
            launches=[int(p['pairs']) for t in profiles.values() for p in t.get('ordered_pairs',[])]
            if pairs or native:
                if not otf or len(launches)!=(otf if key=='pairs' else 0) or any(p<=1 for p in launches):
                    raise ValueError('missing OTF control or pair replay')
                if any(t['gpu_solves']<=0 for t in profiles.values()):
                    raise ValueError('missing GPU solve')
            control='D' if mode=='D' or mode.endswith('-D') else 'C6'
            a=item['nc']
            ref=cases[control]['nc']
            if not a['converged'] or not a['properties']['converged']:
                raise ValueError('assembly control did not converge')
            delta=differences(a['properties'],counterpart['nc']['properties'])
            changed=[int(x['step']) for x,y in zip(a['slabs'],ref['slabs'],strict=True) if x!=y]
            within=differences(a['properties'],ref['properties'])
            if native:
                # No alternative assembly mode in the ordinary binary.
                delta=within
            comparison='control' if native else baseline
            rows.append(dict(assembly=key,mode=mode,control=control,pre=item.get('pre',{}).get('steps'),
                             nc=a['steps'],first_change=min(changed,default=None),changed=len(changed),
                             pre_norms_equal=item['pre']['norms']==cases['C6']['pre']['norms']
                             if mode in ('F','Ffast','M','Mfast') else None,
                             residuals_equal=a['norms']==ref['norms'],band_equal=a['band']==ref['band'],
                             strict_error=item.get('failure'),within_ok=acceptable(within,stress=False),
                             cpu_records=paths.count('cpu') if profile else None,
                             local_records=paths.count('gpu-local') if profile else None,
                             otf_records=otf if profile else None,
                             pair_launches=sum(launches) if pairs or native else None,
                             **{f'vs_{comparison}_'+k:v for k,v in
                                dict(ok=acceptable(delta,stress=False),**delta).items()}))
    write_csv(root/f'assembly-{binary}.csv',rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--work',type=Path)
    args=p.parse_args()
    root=args.root/'nc'
    for path in root.glob('*-fe2.json.gz'):
        check_chain(root,path)
    for path in root.glob('grid-controls-*.json.gz'):
        grid_controls(path)
    for path in root.glob('gpu-*-ordered.json.gz'):
        assembly_controls(root,path.name.removeprefix('gpu-').removesuffix('-ordered.json.gz'))
    for path in root.glob('gpu-*-pairs-*.json.gz'):
        assembly_controls(root,path.name.removeprefix('gpu-').split('-pairs-')[0],pairs=True)
    for path in root.glob('gpu-*-native-*.json.gz'):
        assembly_controls(root,path.name.removeprefix('gpu-').split('-native-')[0],native=True)
    archive(root,args.work)
    fept(root)


if __name__=='__main__':
    main()
