#!/usr/bin/env python3
"""V13 design and analysis. No MPI, accelerator or raw data directory required."""
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'tools'))
SCIENCE=all(importlib.util.find_spec(k) for k in ('numpy','scipy'))
if SCIENCE:
    from benchmark_scf_v10 import prepare, schedule
    from confirm_scf_v13 import assess, summarize, tasks
    from design_scf_v10 import AL, CU
    from nc_check_v13 import cell
    from nc_scf_v13 import deck
    from plan_scf_v13 import basic, dna_pilot, mixed_trials, supplemental
    from report_scf_v7 import keywords
    from report_scf_v13 import acceptable, SCALARS
    from study_scf_v13 import plan_pairs


@unittest.skipUnless(SCIENCE,'NumPy and SciPy required')
class Study(unittest.TestCase):
    root=REPO/'benchmarks/results/rtx5080_scf_v13_20261227'
    inputs=root/'inputs'

    def test_design(self):
        counts=Counter()
        order=Counter()
        for name,spec in [*basic(self.inputs),*dna_pilot(self.root),*mixed_trials(self.root),
                          *(item for i in (1,2,3) for item in supplemental(self.root,i))]:
            self.assertEqual(spec,json.loads((self.root/'specs'/(name+'.json')).read_text()))
            group=name.split('-')[0]
            for phase,index,label in schedule(spec):
                counts[group]+=1
                if index==0 and phase=='t1':
                    order[group,label]+=1
        self.assertEqual([counts[k] for k in ('Cpu','Small','Native','Iron','Widths')],
                         [50,6,72,96,28])
        self.assertEqual(order['Cpu','NS'],6)
        self.assertEqual(order['Cpu','A'],6)
        self.assertEqual(order['DNA','V7'],2)
        self.assertEqual(order['DNA','A'],2)
        self.assertEqual(counts['Floor']+counts['Hold'],304)
        self.assertEqual(counts['Grid']+counts['Basis'],96)
        self.assertEqual(counts['ReplayGrid']+counts['ReplayBasis'],6)
        self.assertEqual([counts['Ref'+str(i)] for i in (1,2,3)],[36,18,18])

    def test_mixed_controls_are_separate(self):
        for name,spec in mixed_trials(self.root):
            s=(self.inputs/(spec['system']+'.dat')).read_text()
            for phase,_,label in schedule(spec):
                _,data,_=prepare(s,spec['cases'][label],phase,False)
                opts=keywords(data)
                self.assertFalse('scf.adaptive.gridfp64' in opts and 'scf.adaptive.basisreuse' in opts)
                self.assertEqual(opts.get('scf.adaptive.trace','off')=='on',phase in ('probe','diag'))
                if phase=='diag':
                    self.assertEqual(int(opts['scf.maxiter']),60)
                    self.assertEqual(float(opts['scf.criterion']),1.e-14)

    def test_nc_inputs(self):
        for system in ('Fe64','FePt'):
            for mode in ('D','C6','F','M'):
                kw=keywords(deck(system,mode,True,False,inputs=self.inputs))
                self.assertEqual(kw['scf.spinpolarization'],'nc')
                self.assertEqual(kw['scf.restart'],'c2n' if mode=='C6' else 'alloff')
                self.assertEqual(kw['scf.stress.tensor'],'off')
                self.assertEqual(kw['scf.adaptive'],'off')
                self.assertNotIn('scf.adaptive.chargescreening',kw)
        self.assertIn('\nAtoms.Number 2\n',cell(self.inputs,'M','.025'))
        with self.assertRaises(ValueError):
            deck('Fe64','F9',True,False,inputs=self.inputs)

    def test_nc_uses_independent_spinor_reference(self):
        from nc_fe64_v13 import check, design, evaluate
        props=dict(converged=True,energy=-2300.,electrons=896.,force=[0.]*192,stress=[],
                   grid=[72,72,36],potential=1.,atoms=[(k,'Fe') for k in range(64)],
                   site_occupation=[],occupation_eigenvalue=[],total_spin=[0.,0.,128.],
                   spins=[[0.,0.,2.]]*64)
        nc=dict(converged=True,N6=20,norms=[1.],steps=22)
        row=dict(tag='q',mode='Ref',properties=props,success=True,scf=nc,
                 restored=False,precision_ok=True,gpu_pre=0,gpu_nc=22,
                 initial=[[0.,0.,2.]]*64,densities=[[d,1.,0.,0.] for d in range(3)],
                 slabs=[dict(step=i,owner=j,elements=72*72*36//8,valid='1',
                             hash=','.join(['0'*16]*4)) for i in range(4) for j in range(8)],
                 bindings=list(range(8)),wall_s=125.,main_s=125.,transfer_s=0.)
        self.assertTrue(check(row)['accepted'])
        for corrupt in (dict(slabs=row['slabs'][:-1]),dict(slabs=row['slabs'][:-1]+row['slabs'][:1]),
                        dict(initial=[[0.,0.,-2.]]*64),dict(densities=[])):
            self.assertFalse(check(dict(row,**corrupt))['accepted'])
        direct=dict(row,mode='D')
        self.assertFalse(check(direct)['accepted'])
        result=check(direct,props)
        self.assertTrue(result['accepted'])
        self.assertEqual((result['electrons'],result['delta_electrons']),(896.,0.))
        self.assertFalse(check(dict(direct,scf=dict(nc,N6=None)),props)['accepted'])
        wrong=dict(props,spins=props['spins'][:-1]+[[8.e-5,8.e-5,2.]])
        self.assertFalse(check(dict(direct,properties=wrong),props)['accepted'])
        pre=dict(converged=True,steps=26,moment=129.)
        staged=dict(direct,mode='C6',pre=pre,gpu_pre=26,main_s=100.,transfer_s=1.,pre_s=24.)
        self.assertFalse(check(staged,props)['accepted'])
        self.assertTrue(check(dict(staged,restored=True),props)['accepted'])
        self.assertFalse(check(dict(staged,restored=True,wall_s=100.),props)['accepted'])
        samples=list(design('explore'))
        self.assertEqual(sum(r['warm'] for r in samples),6)
        for trial in samples:
            trial['accepted']=trial['mode'] in ('D','C6')
        self.assertTrue(evaluate('explore',samples)['eligible'])
        next(t for t in samples if t['mode']=='D' and t['warm'])['accepted']=False
        self.assertFalse(evaluate('explore',samples)['eligible'])
        with self.assertRaises(ValueError):
            evaluate('explore',[t for t in samples if t['mode']!='D'])
        for phase,count in [('pilot',4),('pilotF',4),('confirm',6),('confirmF',24)]:
            jobs=list(design(phase,count))
            self.assertEqual(len(jobs),2*count)
            for j in jobs:
                j.update(accepted=True,wall_s=100. if j['mode']=='D' else 93.+j['pair']*.001)
            self.assertFalse(evaluate(phase,jobs).get('hold',False))
            jobs[1]['accepted']=False
            self.assertTrue(evaluate(phase,jobs)['hold'])
        for n in [4,7,26]:
            with self.assertRaises(ValueError):
                list(design('confirm',n))

    def test_unmeasured_errors(self):
        d=dict.fromkeys(SCALARS,0.)
        self.assertTrue(acceptable(d))
        for value in (None,math.nan,.0001):
            self.assertFalse(acceptable(dict(d,stress=value)))
        self.assertTrue(acceptable(dict(d,stress=None),stress=False))
        self.assertFalse(acceptable(dict(d,stress=None,force=None),stress=False))
        self.assertFalse(acceptable(dict(d,stress=.0001),stress=False))

    def test_whole_basis_counts_for_screening_only(self):
        from report_scf_v13 import screening_comparable
        counts=dict(four=12,five=0,seven=0,failed=0,corrections=24)
        small=dict(product_path='4',product_totals=counts,precision='Mixed',band_gpu=True,
                   workspace_warnings=0,standard=True,converged=True,ref_verified=True,
                   accurate=True,F=2,accepted=False,scope=False)
        self.assertTrue(screening_comparable([small]*16))
        self.assertFalse(small['accepted'])
        self.assertFalse(small['scope'])
        other=dict(small,product_path='5',product_totals=dict(counts,four=0,five=12))
        self.assertFalse(screening_comparable([small,other]))
        self.assertTrue(screening_comparable([other]))
        for key in ('converged','accurate','ref_verified','band_gpu'):
            self.assertFalse(screening_comparable([dict(small,**{key:False})]))
        self.assertFalse(screening_comparable([dict(small,product_totals=dict(counts,failed=1))]))

    def test_power(self):
        stable=[(100.,x) for x in [100.,100.1,100.,100.1]]
        self.assertEqual(plan_pairs('mixed',stable)['planned'],6)
        self.assertTrue(plan_pairs('DNA',stable,fallback=True)['hold'])
        # The previous DNA pilot would be held by the v13 variance gate.
        old=[(526.523,525.195),(525.934,527.421),(527.180,526.004),(534.359,530.982)]
        self.assertTrue(plan_pairs('DNA',old)['hold'])
        noise=[(100.,float(y)) for y in [80,110,95,100]]
        for kind in ('DNA','NC','mixed'):
            self.assertTrue(plan_pairs(kind,noise)['hold'])
            with self.assertRaises(ValueError):
                plan_pairs(kind,stable[:3])

    def test_prospective_confirmations(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'specs').symlink_to(self.root/'specs',target_is_directory=True)
            select=root/'device-selection.json'
            select.write_text(json.dumps(dict(selected=None)))
            self.assertEqual(list(tasks(root,'MixPilot')),[])
            select.write_text(json.dumps(dict(selected='W2')))
            data=[]
            metadata={}
            seeds=set()
            for stage,count in [('MixPilot',8),('MixConfirm',12)]:
                batch=list(tasks(root,stage))
                self.assertEqual(len(batch),count)
                for i,(name,spec) in enumerate(batch):
                    self.assertNotIn(spec['seed'],seeds)
                    seeds.add(spec['seed'])
                    self.assertEqual(set(spec['cases']),{'W1','W2'})
                    metadata[name]=dict(spec=spec,binary='gpu',libraries={},materials={},environment={})
                    for phase,index,label in schedule(spec):
                        # Exaggerate the warm-up time to catch accidental pooling.
                        seconds=500. if phase=='warm' else (100. if label=='W1' else 96.+i/100)
                        data.append({'session':name,'class':stage,'system':spec['system'],'phase':phase,
                                     'index':index,'label':label,'timed':phase=='t1','wall_s':seconds,
                                     'accepted':True,'workspace_warnings':0})
                summarize(root,data,metadata)
            result=json.loads((root/'device-confirmation.json').read_text())
            self.assertTrue(result['supported'])
            for name in (AL,CU):
                self.assertEqual(result[name]['n'],6)
                self.assertEqual(result[name]['baseline_s'],100.)
            data[-1]['accepted']=False
            summarize(root,data,metadata)
            self.assertFalse(json.loads((root/'device-confirmation.json').read_text())['supported'])
            pilot=root/'device-pilot.json'
            sizes=json.loads(pilot.read_text())
            sizes[CU].update(hold=True,planned=None)
            pilot.write_text(json.dumps(sizes))
            self.assertEqual(list(tasks(root,'MixConfirm')),[])
            select.write_text(json.dumps(dict(selected='GD')))
            with self.assertRaises(ValueError):
                list(tasks(root,'MixConfirm'))
            dna=root/'dna-pilot.json'
            dna.write_text(json.dumps(dict(hold=True,planned=None)))
            self.assertEqual(list(tasks(root,'DNAConfirm')),[])
            dna.write_text(json.dumps(dict(hold=False,planned=6)))
            self.assertEqual(len(list(tasks(root,'DNAConfirm'))),6)
            pairs=[(dict(index=j%2,wall_s=100.),dict(index=1-j%2,wall_s=100.+j/100)) for j in range(6)]
            self.assertTrue(assess(pairs,'DNAConfirm',True)['noninferior'])
            self.assertFalse(assess(pairs,'DNAConfirm',False)['noninferior'])
            with self.assertRaises(ValueError):
                assess(pairs[::2],'DNAConfirm',True)

    def test_staged_transfer_vs_convergence(self):
        from report_nc_scf_v13 import stage_evidence
        scf=('<DFT> NormRD = 1.e-7\n<DFT> Uele = -5 dUele = 0\n'
             '<DFT> SCF converged after 1 steps (limit 1), residual 1.e-7, '
             'scf.criterion 1.e-10, |delta Uele| 0\n')
        detail=('source=file generation=7 grid=32x32x32 ranks=8 iterations=1 converged=1 '
                'electrons=64 target=64 moment=5 saved=1 status=ok')
        pre=('<nc_stage> generation=7 transfer=file density_only=0\nWelcome to OpenMX\n'+scf+
             '<nc_stage> phase=collinear '+detail+' read=0\n<nc_stage> phase=collinear finished=1\n')
        post=('Welcome to OpenMX\nThe collinear charge density is read\n'
              '<nc_stage> source=file generation=7 restored=1 B2D=1\nFound restart files\n'+scf+
              '<nc_stage> phase=nc '+detail+' read=1\n<nc_stage> phase=nc finished=1\n')
        self.assertTrue(stage_evidence(pre+post,8,64)['completed'])
        for old,new in [('B2D=1','B2D=0'),('generation=7','generation=8'),
                        ('electrons=64','electrons=63'),('32x32x32','32x32x16'),
                        ('read=1','read=0'),('Found restart files','Could not find restart files')]:
            self.assertFalse(stage_evidence(pre+post.replace(old,new),8,64)['transfer_ok'])
        capped=post.replace('SCF converged','SCF unconverged').replace('converged=1','converged=0')
        capped=capped.replace('status=ok','status=unconverged').replace('finished=1','finished=0')
        incomplete=stage_evidence(pre+capped,8,64)
        self.assertTrue(incomplete['transfer_ok'])
        self.assertFalse(incomplete['completed'])
        self.assertFalse(incomplete['nc']['converged'])

    def test_fept_extra_control(self):
        from nc_fe64_v13 import fept_ready
        from report_nc_scf_v13 import same_binary
        with TemporaryDirectory() as work:
            path=Path(work)/'fept-functional.csv'
            data=('tag,mode,soc,functional_ok,read_required,read_verified\n'
                  'FePt-D-on,D,True,True,False,False\nFePt-D-off,D,False,True,False,False\n'
                  'FePt-C6-off,C6,False,True,True,True\nFePt-C6-on-pcf,C6,True,True,True,True\n')
            path.write_text(data)
            self.assertFalse(fept_ready(path.parent))
            path.write_text(data+'FePt-C6-on,C6,True,True,True,True\n')
            self.assertTrue(fept_ready(path.parent))
        files={'up':'a','down':'b'}
        scf=dict(steps=2,band=[-2.,-3.],norms=[1.,.001])
        props=dict(atoms=[(1,'Fe')],energy=-20.,electrons=64.,grid=[8,8,8],force=[0.]*3,
                   stress=[],potential=0.,total_spin=[0.,0.,1.],spins=[[0.,0.,1.]],
                   site_occupation=[],occupation_eigenvalue=[])
        control=dict(executable='pcf',libraries={},materials={},ranks=1,threads=1,bindings=['0'],
                     mode='C6',cpu=True,soc=True,success=True,properties=props,pre=dict(scf,files=files),
                     scf=scf,initial=[[0.,0.,1.]],densities=[[1.]*4]*3,
                     slabs=[dict(step=i,owner=0,valid='1',hash=','.join(['0'*16]*4)) for i in range(4)])
        stage=dict(control,mode='F',stage_check=dict(completed=True),staged_files=files)
        self.assertTrue(same_binary(control,stage)['matched_grid'])
        self.assertFalse(same_binary(control,dict(stage,staged_files={}))['matched_checkpoint'])
        with self.assertRaises(ValueError):
            same_binary(control,dict(stage,executable='nc_b'))
        with self.assertRaises(ValueError):
            same_binary(control,dict(stage,slabs=stage['slabs'][:-1]))

    def test_nc_projection_decisions(self):
        from nc_check_v13 import prediction_trace
        from nc_projected_v13 import fe64
        from report_scf_v7 import unpack
        kw=keywords(fe64(self.inputs))
        self.assertEqual(kw.pop('scf.ncinitialization'),'projected')
        self.assertEqual(kw,keywords(deck('Fe64','D',True,False,inputs=self.inputs)))
        trial=unpack(self.root/'nc'/'gpu-p.json.gz')['runs']['P']
        seq,rows,norms=trial['prediction'],trial['splits'],trial['nc']['norms']
        result=prediction_trace(seq,rows,norms,8,150,(26,52))
        self.assertEqual((result['after'],result['reason']),(19,'return_to_nc'))
        for bad in [rows[:-1],[dict(rows[0],mu='0')]+rows[1:],
                    [dict(rows[0],up='23',down='29')]+rows[1:],
                    [dict(rows[0],top='.002')]+rows[1:]]:
            with self.assertRaises(ValueError):
                prediction_trace(seq,bad,norms,8,150)
        with self.assertRaises(ValueError):
            prediction_trace(seq,rows,norms[:20],8,150)  # Only one full NC step.
        for reason,change in [('occupied_tail',dict(top='.002')),
                              ('insufficient_states',dict(valid='0'))]:
            early=[seq[0],dict(seq[1],reason=reason,top='.002',restore='1',R2='-1',completed='0'),
                   dict(seq[-1],return_after='2',reason=reason)]
            out=prediction_trace(early,[dict(rows[0],**change)]+rows[1:8],norms,8,150)
            self.assertTrue(out['restored'])
            self.assertEqual(out['completed'],0)

    def test_nc_operator_matching(self):
        import numpy as np
        from nc_projected_v13 import operator_error
        with TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'reference',Path(tmp)/'comparison'
            ref=np.array([1.,-1.j,1.j,1.],dtype=np.complex128)
            ref.tofile(a)
            ref.tofile(b)
            self.assertEqual(operator_error(a,b,2)['changed'],0)
            ref.conj().tofile(b)
            diff=operator_error(a,b,2)
            self.assertEqual((diff['changed'],diff['max_abs']),(2,2.))
            self.assertAlmostEqual(diff['relative'],math.sqrt(2.))
            for bad in (ref[:-1],ref.copy()+np.nan):
                bad.tofile(b)
                with self.assertRaises(ValueError):
                    operator_error(a,b,2)

    def test_nc_occupied_comparison(self):
        import numpy as np
        from check_nc_matrices_v13 import compare_occupied,eigenpairs
        with TemporaryDirectory() as tmp:
            left,right=Path(tmp)/'a',Path(tmp)/'b'
            def capture(path,count):
                path.mkdir()
                e=np.array([-.1,0.,.1,.2])[:count]
                c=np.eye(4,dtype=np.complex128)
                c[:,:count]*=(1.j if count==3 else 1.)
                c[:,count:]=np.nan  # Padded columns are not part of the solve.
                e.tofile(path/'nc-project-0-e.bin')
                c.T.ravel(order='F').tofile(path/'nc-project-0-ct.bin')
                files={}
                eigenpairs(path,0,2,count,files)
                return dict(temperature=300,electrons=1.5,common_mu=0.,
                            kpoints=[dict(k=0,n=2,kept=count,files=files)])
            a,b=capture(left,3),capture(right,4)
            record,=compare_occupied(left,right,a,b)
            self.assertEqual(record['eigenvalue'],0.)
            self.assertLess(record['density'],1.e-60)
            self.assertLess(record['energy_density'],1.e-60)
            ct=left/'nc-project-0-ct.bin'
            np.eye(4,dtype=np.complex128).tofile(ct)
            with self.assertRaises(ValueError):
                list(compare_occupied(left,right,a,b))

    def test_nc_capture(self):
        import numpy as np
        from scipy.linalg import block_diag
        from check_nc_matrices_v13 import check, chemical
        # Two k points, complex overlap, unequal populations and a padded
        # transposed output. An adjoint in place of the transpose is wrong.
        with TemporaryDirectory() as work:
            d=Path(work)
            rows=[]
            spectra=[]
            for k in range(2):
                t=np.array([[1,.3j],[.1,.7]])
                s=t.conj().T@t
                e=np.array([-.12,-.04,.04,.18])+.01*k
                hu=t.conj().T@np.diag(e[[0,2]])@t
                hd=t.conj().T@np.diag(e[[1,3]])@t
                a=np.linalg.inv(t)
                ct=block_diag(a,a)[:,[0,2,1,3]].T
                ct[-1]=0.
                for key,m in dict(h11=hu,h22=hd,h12=.04*s,s=s,ct=ct,e=e[:3]).items():
                    m.ravel(order='F').tofile(d/f'nc-project-{k}-{key}.bin')
                spectra.append(e[:3])
                rows.append(dict(step='2',k=str(k),n='2',kept='3',up='2',down='1',valid='1'))
            mu=chemical(spectra,1.6,1200*.00008617251324/27.2113845)
            for row in rows:
                row['mu']=str(mu)
            result=check(d,rows,electrons=1.6)
            self.assertAlmostEqual(result['number'],1.6)
            self.assertGreater(result['kpoints'][1]['original_residual'],.01)
            self.assertGreater(result['kpoints'][0]['gap'],0.)
            with self.assertRaises(ValueError):
                check(d,[dict(rows[0],up='1',down='2'),rows[1]],electrons=1.6)
            with self.assertRaises(ValueError):
                check(d,[dict(rows[0],top='0'),rows[1]],electrons=1.6)
            ct.conj().ravel(order='F').tofile(d/'nc-project-1-ct.bin')
            with self.assertRaises(ValueError):
                check(d,rows,electrons=1.6)

    def test_history_snapshots(self):
        from history_scf_v13 import summary, SPLITS
        from report_scf_v7 import unpack
        a,b=[unpack(self.root/'history'/f'dna-v7-difference-{bits}.json.gz') for bits in (64,32)]
        self.assertEqual(a['source'],b['source'])
        self.assertEqual(len(a['source']),18*len(SPLITS))
        for x,y in zip(summary(a),summary(b),strict=True):
            self.assertEqual((x['step'],x['raw_bytes']),(y['step'],y['raw_bytes']))
            self.assertEqual(x['stored_bytes'],x['raw_bytes'])
            self.assertLess(y['stored_bytes'],y['raw_bytes'])
            self.assertLess(x['residual_relative'],1.e-12)
            self.assertLess(x['density_relative'],1.e-12)
        b['trials'][-1]['parts'].pop()
        with self.assertRaises(ValueError):
            list(summary(b))
        a['trials'][0]['previous']*=1.5
        with self.assertRaises(ValueError):
            list(summary(a))

    def test_history_samples(self):
        from copy import deepcopy
        from live_history_scf_v13 import diagnostics,payload_bytes
        self.assertEqual(payload_bytes('raw',[3,2,2],3,2,2),4*2*12*3*8)
        self.assertEqual(payload_bytes('fp64',[3,2,2],3,2,2),4*2*12*3*8)
        self.assertEqual(payload_bytes('fp32',[3,2,2],3,2,2),4*2*(12*8+2*(12*4+2*8)))
        with self.assertRaises(ValueError):
            payload_bytes('fp32',[3,2,2],0,2,2)
        record=dict(metadata=dict(spec=dict(system='DNA',ranks=2)),
                    trial=dict(steps=23,start=23,history=50,grid=[2,2,2]),
                    samples=[['3 2 4 1 128 0 .25 16 .5 4 0 0 1'],['3 2 4 1 128 0 .25 16 .5']])
        row,=diagnostics(record)
        self.assertAlmostEqual(row['condition'],4.)
        self.assertAlmostEqual(row['scaled_condition'],1.)
        self.assertAlmostEqual(row['relative'],.125)
        force=deepcopy(record)
        force['force_update']=True
        for rank in force['samples']:
            rank.append(rank[0].replace('128 0','128 1'))
        self.assertEqual(list(diagnostics(force)),[row])
        force['samples'][0][-1]=force['samples'][0][-1].replace('3 2 4','4 2 4')
        with self.assertRaises(ValueError):
            list(diagnostics(force))
        for invalid in ('4 2 4 1 128 0 .25 16 .5','3 2 4 1 128 0 nan 16 .5','3 2 5 1 128 0 .25 16 .5'):
            record['samples'][1]=[invalid]
            with self.assertRaises(ValueError):
                list(diagnostics(record))

    def test_nc_residual_decomposition(self):
        from copy import deepcopy
        from nc_residual_v13 import characterize, components
        # Two unequal slabs; the sixth and seventh calls straddle the
        # iteration renumbering of openmx_scf_diisk_history.
        norm=round(math.sqrt(14./9.),12)
        data=dict(calculation=dict(ranks=2,properties=dict(grid=[1,1,3]),
                                    scf=dict(norms=[1.]*4+[norm]*3)),
                  records=[[[j,j-1,1,1.,0.,4.,14.] for j in (5,6,5)],
                           [[j,j-1,2,0.,4.,5.,14.] for j in (5,6,5)]])
        rows=list(components(data))
        self.assertEqual([r['step'] for r in rows],[5,6,7])
        self.assertAlmostEqual(rows[0]['charge'],1/3)
        self.assertAlmostEqual(rows[0]['longitudinal'],2/3)
        self.assertAlmostEqual(rows[0]['transverse'],1.)
        self.assertAlmostEqual(rows[0]['magnetic_fraction'],13/14)
        data['calculation']['mode']='D'
        first,last=characterize(data)
        self.assertEqual((first['magnetic_majority'],last['samples']),(3,3))
        self.assertAlmostEqual(first['median_fraction'],13/14)
        self.assertEqual(last['charge_le_1em6'],0)
        force=deepcopy(data)
        for rank in force['records']:
            rank.append(rank[-1].copy())
        with self.assertRaises(ValueError):
            list(components(force))
        force['force_update']=True
        self.assertEqual(list(components(force)),rows)
        force['records'][1][-1][3]+=1.
        with self.assertRaises(ValueError):
            list(components(force))
        for field,value in [(0,6),(2,1),(3,-1.),(4,1.),(5,float('nan')),(6,13.)]:
            bad=deepcopy(data)
            bad['records'][1][0][field]=value
            with self.assertRaises(ValueError):
                list(components(bad))
        bad=deepcopy(data)
        bad['calculation']['scf']['norms'][6]+=2e-7
        with self.assertRaises(ValueError):
            list(components(bad))
        data['records'][0].pop()
        with self.assertRaises(ValueError):
            list(components(data))

    def test_staged_checkpoints(self):
        import numpy as np
        from benchmark_adaptive_scf import digest
        from nc_residual_v13 import checkpoint_errors, physical_input
        deck='System.Name pre\n1 Fe 1.42 0 0 8 6\nscf.restart.filename pre\nscf.Kgrid 2 2 2'
        actual=deck.replace('pre','ncpre_88').replace('1.42','1.4199999999999999')
        self.assertEqual(physical_input(deck),physical_input(actual))
        for bad in (actual.replace('8 6','7 7'),actual.replace('2 2 2','2 1 2')):
            self.assertNotEqual(physical_input(deck),physical_input(bad))
        with self.assertRaises(ValueError):
            physical_input(actual.replace('8 6','Inf 6'))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            pre=dict(files={},grid=[1,3,1])
            for name in ('pre','ncpre_88'):
                (path/(name+'.crst_check')).write_text('2 1 3 1 1\n')
                for rank in (0,1):
                    for spin in (0,1):
                        file=path/f'{name}.crst{spin}_{rank}_0'
                        np.zeros(2-rank).tofile(file)
                        if name=='pre':
                            pre['files'][file.name]=digest(file)
            def audit():
                return list(checkpoint_errors(path,path,pre,'ncpre_88',2))
            self.assertTrue(all(t['F']==t['C6'] for t in audit()))
            target=path/'ncpre_88.crst1_0_0'
            np.array([-0.,.125]).tofile(target)
            changed=audit()[1]
            self.assertEqual((changed['opposite_zero'],changed['changed'],changed['max_abs']),(1,1,.125))
            for x in ([0.],[0.,np.nan]):
                np.array(x).tofile(target)
                with self.assertRaises(ValueError):
                    audit()

    def test_nc_grid_capture(self):
        import struct
        import numpy as np
        from nc_roundoff_v13 import fingerprint, read_slabs
        plus=np.zeros(4096,dtype=np.float64)
        minus=plus.copy()
        minus[0]=-0.
        self.assertEqual(fingerprint(plus),fingerprint(minus))
        self.assertNotEqual(fingerprint(plus),fingerprint(minus,normalize_zero=False))
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            path=d/'nc-slab.0.bin'
            nc=dict(slabs=[])
            with path.open('wb') as f:
                for j in range(4):
                    hashes=[]
                    for k in range(4):
                        x=np.array([j,-0.,k],dtype=np.float64)
                        h=fingerprint(x)
                        hashes.append(h)
                        f.write(struct.pack('=QQ',3,int(h,16)))
                        f.write(x.tobytes())
                    nc['slabs'].append(dict(elements='3',hash=','.join(hashes)))
            observed=read_slabs(d,nc,1)
            self.assertEqual(observed[2,0][1,0],2.)
            self.assertEqual(observed[1,0][3,2],3.)
            corrupt=bytearray(path.read_bytes())
            corrupt[-1]^=1
            path.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                read_slabs(d,nc,1)

    def test_grid_replay_evidence(self):
        from device_scf_v13 import device_stdout, replay
        notice=('<OpenMX_MGPU> band-group total_gpus=0 scope=band kpoint=2 kpoints=8 '
                'group_gpus=0 used_gpus=0 devices=none owner=0 reason=insufficient\n')
        line='<basis_finish> step=15 owner=2 products=5 corrections=2 ok=1 finish_s=2.352e-3\n'
        for i in range(len(line)):
            self.assertEqual(device_stdout(line[:i]+notice*2+line[i:]),line)
        self.assertEqual(device_stdout('<unknown> failure\n'),'<unknown> failure\n')
        row=dict(session='ReplayTiles-input',system='input',M=1,N6=1,start=1,ranks=2)
        events=[dict(NormRD=1.,grid_replay=[])]
        def observation(rank,part):
            entry=dict(owner=rank,part=part,df=1,fp64=1,n=4,ref2=4.,err2=1.,peak=.5,
                       tiles=2 if part=='D' else 0,centers=0,tile_bytes=8,
                       tile_upload=1.,orbitals=2.)
            return dict(entry,**{k+s:1 for k in ('upload','kernel','download','in','out')
                                 for s in ('','64')})
        data=events[0]['grid_replay']
        data.extend(observation(rank,part) for rank in range(2) for part in ('H','D'))
        h,d=replay(row,events)
        self.assertEqual((d['tiles'],d['rel_l2'],h['DF_in_B']),(4,.5,2))
        data.pop()
        h,d=replay(row,events)
        self.assertTrue(h['complete'])
        self.assertFalse(d['complete'])
        self.assertNotIn('rel_l2',d)

    def test_band_basis(self):
        import numpy as np
        from basis_scf_v13 import load,metrics
        # Arbitrary complex rotations in a degenerate occupied group must
        # preserve both the principal angles and the weighted density.
        a=np.diag([-.1,-.1,.3,.45]).astype(complex)
        z=np.eye(4,dtype=complex)
        z[1,2]=.15j
        x=np.eye(4,dtype=complex)[:,:3]
        x[:2,:2]=np.array([[1.,1j],[1j,1.]])/np.sqrt(2)
        e=np.array([-.1,-.1,.3])
        with TemporaryDirectory() as work:
            p=Path(work)/'refined-0-5-1.bin'
            with p.open('wb') as out:
                np.array([13,4,3,100.,.0,0,5,0,0,1,1,1,1,0,0]).tofile(out)
                a.ravel(order='F').tofile(out)
                z.ravel(order='F').tofile(out)
                np.array([1.,3,5,2]).tofile(out)
                e.tofile(out)
                x.ravel(order='F').tofile(out)
            info,matrices=load(p)
            self.assertEqual((info['columns'],info['step']),(3,5))
            ok=metrics(*matrices,100.,0.,3)
            for key in ('relative_residual','orthogonality_F','max_angle_rad','density_relative',
                        'occupied_relative','occupied_eigen_max','weighted_relative',
                        'occupied_block_relative','occupied_ritz_max'):
                self.assertLess(ok[key],1.e-12)
            # Rotating two *different* occupied eigenvalues changes the
            # individual residuals without changing the occupied subspace.
            split=a.copy()
            split[0,0]=-.25
            rotated=metrics(split,z,e,x,100.,0.,3)
            self.assertGreater(rotated['occupied_relative'],.1)
            self.assertGreater(rotated['occupied_eigen_max'],.1)
            self.assertLess(rotated['occupied_block_relative'],1.e-12)
            self.assertLess(rotated['occupied_ritz_max'],1.e-12)
            singular=x.copy()
            singular[:,0]=singular[:,1]
            with self.assertRaisesRegex(ValueError,'rank-deficient'):
                metrics(a,z,e,singular,100.,0.,3)
            excited=x.copy()
            excited[:,2]=np.array([0,0,0,1])
            tail=metrics(a,z,e,excited,100.,0.,3)
            self.assertEqual(tail['largest_residual_column'],3)
            self.assertLess(tail['occupied_relative'],1.e-12)
            self.assertGreater(tail['relative_residual'],.1)
            x[3,0]=.1
            bad=metrics(a,z,e,x,100.,0.,3)
            self.assertGreater(bad['relative_residual'],.01)
            self.assertGreater(bad['max_angle_rad'],.01)
            self.assertGreater(bad['occupied_block_relative'],.01)
            self.assertGreater(bad['density_relative'],.01)

    def test_transfer_coverage(self):
        from transfer_scf_v13 import extract
        # Host calls are not device copies. A missing MPI receive size
        # must not become an observed zero.
        db=sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE StringIds (id,value);
            INSERT INTO StringIds VALUES(1,'cudaMemcpyAsync'),(2,'MPI_Allreduce');
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (nameId,globalTid,start,end);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(1,16777217,10,12);
            CREATE TABLE MPI_COLLECTIVES_EVENTS (textId,globalTid,start,end,size,recvSize);
            INSERT INTO MPI_COLLECTIVES_EVENTS VALUES(2,16777218,12,14,16,NULL);
        """)
        missing=extract(db)
        self.assertEqual({r['family'] for r in missing},{'host API','MPI'})
        self.assertTrue(all(r['recv_B'] is None for r in missing))
        db.executescript("""
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id,label);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES(12,'HtoD');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (copyKind,globalPid,start,end,bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(12,16777216,5,6,40),(12,16777216,7,9,216);
        """)
        row,=(r for r in extract(db) if r['family']=='device')
        self.assertEqual((row['pid'],row['size_B'],row['calls']),(1,256,2))
        self.assertAlmostEqual(row['sum_s'],3.e-9,places=16)


if __name__=='__main__':
    unittest.main()
