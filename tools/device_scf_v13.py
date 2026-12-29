"""Execution-path checks for the v13 grid and first-pass basis experiments."""
import math
import re
from statistics import mean

from benchmark_adaptive_scf import differences
from confirm_scf_v13 import MIXED
from design_scf_v10 import AL, CU
from report_scf_v7 import records, write_csv
from report_scf_v10 import dump, group, one, only


SERIES=('Grid','Basis','ReplayGrid','ReplayBasis','ReplayTiles',*MIXED)
GRID={'G0':0,'GH':1,'GD':2,'GHD':3,'G64':4}
WARM={'W1':0,'W0':1,'W2':2}


def device_stdout(text):
    """Unsplice the complete, line-terminated stderr notice from buffered stdout.

    Each rank owns a separate log but its stderr can still land across a
    4096-byte write boundary. Never fill or infer a missing numeric value.
    """
    return re.sub(r'<OpenMX_MGPU> band-group total_gpus=0 scope=band kpoint=\d+ '
                  r'kpoints=\d+ group_gpus=0 used_gpus=0 devices=none owner=0 reason=insufficient\n',
                  '',text)


def sample_device(log, row, steps):
    if row['session'].split('-')[0] not in SERIES:
        return
    for kind in ('scf_grid','basis_probe','basis_save','basis_finish','grid_replay'):
        for record in records(log, '<'+kind+'> '):
            i=int(record['step'])
            if not 1<=i<=len(steps) or not 0<=int(record['owner'])<row['ranks']:
                raise ValueError('device event outside SCF or rank range')
            steps[i-1].setdefault(kind,[]).append(record)
    for event in steps:
        for kind in ('scf_grid','basis_probe','basis_save','basis_finish','grid_replay'):
            if kind in event:
                event[kind].sort(key=lambda e:(int(e['owner']),e.get('part',''),int(e.get('k',0)),
                                                int(e.get('spin',0)),int(e.get('pass',0))))
    end=list(records(log,'<scf_grid_end> '))
    if end:
        row['grid_end'],=end


def grid_policy(row,events):
    mode=GRID.get(row['label'],0)
    trace=row['traced']
    result={'grid_ok':True,'first_grid':None,'first_mixed_h64':None,'first_mixed_d64':None}
    if not trace and not mode:
        return result
    if 'grid_end' not in row or int(row['grid_end']['policy'])!=mode:
        result['grid_ok']=False
        return result
    first=int(row['grid_end']['first'])
    result['first_grid']=first or None
    if not trace:
        return result
    streak=0
    transition=0
    seen=0
    unexpected=0
    missing=0
    for i,event in enumerate(events,1):
        items=event.get('scf_grid',[])
        if sorted(int(e['owner']) for e in items)!=list(range(row['ranks'])):
            missing+=1
            continue
        sample=min(int(e['sample']) for e in items)
        if not transition and mode in (1,2,3):
            if sample==1 and any(not 0<=float(e['r2'])<=1.e-12 for e in items):
                raise ValueError('FP64 grid switch used an invalid residual')
            streak=streak+1 if sample==1 else 0
            if streak>=2:
                transition=i+1
        expected=3 if mode==4 else mode if transition and i>=transition else 0
        for item in items:
            mixed=bool(int(item['mixed']))
            if (int(item['mask'])!=expected or int(item['policy'])!=mode or
                    int(item['first'])!=transition or mixed!=(i<=row['M'])):
                unexpected+=1
            used=int(item['observed'])
            seen|=used
            for bit,offset,part in ((1,0,'h'),(2,3,'d')):
                flags=(used>>offset)&7
                wanted=4 if mixed and not expected&bit else 1
                if flags and flags!=wanted:
                    unexpected+=1
                if flags==1 and mixed and not result['first_mixed_'+part+'64']:
                    result['first_mixed_'+part+'64']=i
    if first != (1 if mode==4 else transition) or int(row['grid_end']['observed'])!=seen:
        unexpected+=1
    if not (seen&7 and seen&56):
        missing+=1
    result.update(grid_ok=not (unexpected or missing),mismatches=unexpected,missing=missing)
    return result


def basis_policy(row, events):
    # The current pass-2 basis is never selected using the previous residual.
    policy=WARM.get(row['label'],0)
    last={}
    tests=reject=skip=miss=avoided=unknown=errors=tries2=0
    host=device=0
    total=dict((key,0.) for key in ('select_s','test_s','cold_s','upload_s','submit_s','sync_s',
                                     'prior_s','transfer_s','finish_s','download_s'))
    to_device=to_host=0
    for step,event in enumerate(events,1):
        for e in event.get('basis_probe',[]):
            key=tuple(int(e[k]) for k in ('owner','k','spin','n'))
            attempted=int(e['tried'])
            response=int(e['result'])
            choice=int(e['choice'])
            shadow=int(e['shadow'])
            if int(e['policy'])!=policy or shadow and (choice!=2 or not attempted):
                errors+=1
            for field in total:
                if field in e and float(e[field])>=0:
                    total[field]+=float(e[field])
            if int(e['host']) and attempted:
                to_device+=16*key[-1]**2+8*key[-1]
            if int(e['pass'])==2:
                tries2+=attempted
                if choice==2 or shadow:
                    errors+=1
                continue
            if int(e['host']):
                host+=1
            else:
                device+=1
            previous=last.get(key)
            eligible=previous==(step-1,True) and float(e['prior_r2'])>1.e-8
            if (policy==1 and attempted or choice==2 and (policy!=2 or not eligible) or
                    choice==1 and policy==2 and eligible or
                    choice==1 and int(e['generation'])!=step-1 or
                    choice==2 and int(e['warm'])):
                errors+=1
            last[key]=(step,choice==1 and response<0)
            tests+=choice==1
            reject+=choice==1 and response<0
            skip+=choice==2
            miss+=bool(shadow) and response==1
            avoided+=bool(shadow) and response<0
            unknown+=bool(shadow) and response==0
        for item in event.get('basis_finish',[]):
            total['finish_s']+=float(item['finish_s'])
        for item in event.get('basis_save',[]):
            to_host+=int(item['bytes'])
            total['download_s']+=float(item['download_s'])
    return dict(basis_ok=not errors and (not row['traced'] or host+device>0),basis_errors=errors,
                host_first=host,device_first=device,first_tests=tests,rejections=reject,second_tests=tries2,
                skipped=skip,shadow_reject=avoided,shadow_accept=miss,shadow_error=unknown,
                staged_basis_H2D_B=to_device,staged_basis_D2H_B=to_host,
                **{'owner_sum_'+k:v for k,v in total.items()})


def replay(row,events):
    landmarks=(('first_pulay',row['start']),('N6',row['N6']),('pre_confirmation',row['M']))
    for i,event in enumerate(events[:row['M']],1):
        for part in ('H','D'):
            costs=only(event.get('grid_replay',[]),part=part)
            valid=[e for e in costs if int(e['df'])>0 and int(e['fp64'])>0 and int(e['n'])>0]
            complete=sorted(int(e['owner']) for e in valid)==list(range(row['ranks']))
            result=dict(session=row['session'],system=row['system'],step=i,part=part,NormRD=event['NormRD'],
                        point='+'.join(k for k,j in landmarks if i==j),ranks=len(valid),complete=complete)
            if complete:
                denom=math.fsum(float(e['ref2']) for e in valid)
                err=math.fsum(float(e['err2']) for e in valid)
                result.update(values=sum(int(e['n']) for e in valid),max_abs=max(float(e['peak']) for e in valid),
                              rel_l2=math.sqrt(err/denom) if denom>0 else None)
                for suffix in ('','64'):
                    label='FP64' if suffix else 'DF'
                    for name in ('upload','kernel','download'):
                        result[label+'_'+name+'_max_s']=max(float(e[name+suffix]) for e in valid)
                    for name in ('in','out'):
                        result[label+'_'+name+'_B']=sum(int(e[name+suffix]) for e in valid)
                if all('tiles' in e for e in valid):
                    for field in ('tiles','centers','tile_bytes'):
                        result[field]=sum(int(e[field]) for e in valid)
                    for field in ('tile_upload','orbitals'):
                        result[field+'_max_s']=max(float(e[field]) for e in valid)
                    if result['centers']>result['tiles'] or part=='H' and result['tiles']:
                        raise ValueError('inconsistent density replay buffers')
            yield result


def inspect(row,events):
    if row['class'] not in SERIES:
        return
    grid=grid_policy(row,events)
    basis=basis_policy(row,events)
    counts=row['product_totals']
    valid=(counts.get('five',0)>0 and not counts.get('four') and not counts.get('seven')
           and counts['corrections']==2*counts['five'] and not counts.get('failed')
           and not row['workspace_warnings'] and row['M']>0
           and (row['F']>=2 or row['phase']=='diag' and row['steps']==row['scf_limit'] and row['F']==1)
           and row['precision']=='Mixed' and row['band_gpu'] and grid['grid_ok'] and basis['basis_ok'])
    row.update(grid)
    row.update(device_policy_ok=valid)
    if row['traced']:
        row.update(basis)
    if not valid:
        row['scope']=row['accepted']=False


def report_devices(root, rows, timelines):
    grid=[]
    reruns=[]
    choices=[]
    runs=[r for r in rows if r['class'] in SERIES]
    for r in runs:
        if r['class'] in ('ReplayGrid','ReplayTiles'):
            comparison=list(replay(r,timelines[r['session'],r['job']]))
            r['replay_complete']=bool(comparison) and all(e['complete'] for e in comparison)
            grid.extend(comparison)
            if r['class']=='ReplayTiles':
                prior=one(runs,system=r['system'],**{'class':'ReplayGrid'})
                old=timelines[prior['session'],prior['job']]
                new=timelines[r['session'],r['job']]
                residual=max((abs(float(x['NormRD'])-float(y['NormRD']))
                              for x,y in zip(new,old)),default=None)
                reruns.append(dict(system=r['system'],old=prior['session'],new=r['session'],
                                   old_steps=len(old),new_steps=len(new),peak_residual_change=residual,
                                   identical_grid=r['density_sha256']==prior['density_sha256'],
                                   both_valid=prior['accepted'] and r['accepted'],
                                   all_replayed=r['replay_complete'],**differences(r,prior)))
    if grid:
        write_csv(root/'grid-replay.csv',grid)
    if reruns:
        write_csv(root/'grid-repeatability.csv',reruns)
    for method,control in [('Grid','G0'),('Basis','W1')]:
        for (name,case),data in group(only(runs,**{'class':method}),'system','case').items():
            if not only(data,phase='diag') or not only(data,timed=True):
                continue
            groups=group(data,'label')
            reference=groups[control,]
            def extract(batch):
                warm=one(batch,phase='warm')
                timed=one(batch,phase='t1')
                diag=one(batch,phase='diag')
                return (diag['N6'],timed['wall_s'],diag['scope'] and timed['accepted'] and warm['accepted'])
            a,t0,good=extract(reference)
            for (label,),batch in groups.items():
                b,t1,eligible=extract(batch)
                diff=b-a if b is not None and a is not None else None
                choices.append(dict(system=name,case=case,control=control,label=label,N6=b,delta_N6=diff,
                                    baseline_s=t0,wall_s=t1,ratio=t1/t0,all_valid=eligible and good,
                                    advance=good and eligible and diff is not None and diff<=1 and t1<t0))
    if choices:
        write_csv(root/'device-exploration.csv',choices)
    if len(choices)==32:
        options=[]
        for (label,),batch in group(only(choices,case='NS'),'label').items():
            if len(batch)==2 and {e['system'] for e in batch}=={AL,CU} and all(e['advance'] for e in batch):
                options.append((math.exp(mean(math.log(e['ratio']) for e in batch)),label))
        dump(root/'device-selection.json', dict(candidates=sorted(options),
             selected=min(options)[1] if options else None, exploratory=True))
