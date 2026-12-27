#!/usr/bin/env python3
"""Offline tests of the v10 research protocol. Requires NumPy and SciPy."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
SCIENCE = all(importlib.util.find_spec(k) for k in ('numpy','scipy'))
if SCIENCE:
    from benchmark_scf_v10 import metrics, prepare, schedule
    from design_scf_v10 import AL, CU, FE, MODES, iron, power_design, series
    from harvest_scf_v10 import check_screening, control_spectrum, memory_report
    from inputs_scf_v10 import geometry, kerker_factor, registrations
    from plan_scf_v10 import (FACTORS, GRID, HISTORY, HISTORIES, STRENGTHS, SYSTEMS,
                              choose_strength, select_control)
    from report_scf_v10 import (accuracy, check_launch, dna_contrasts, matched_rates, paired,
                               repeatability, residual_change, sign_test, spin_component)


@unittest.skipUnless(SCIENCE,'v10 analysis requires NumPy and SciPy')
class ProtocolTests(unittest.TestCase):
    inputs=Path(__file__).resolve().parents[1]/'benchmarks/results/rtx5080_scf_v10_20261226/inputs'

    def test_independent_starts(self):
        control={s:dict(normal={HISTORY:15},screen={HISTORY:7}) for s in SYSTEMS}
        tasks=dict(item for mode in MODES for item in series(self.inputs,control,mode))
        self.assertEqual(sum(len(list(schedule(t))) for k,t in tasks.items() if k.startswith('Native-')),54)
        self.assertEqual(sum(len(list(schedule(t))) for k,t in tasks.items()
                             if k.startswith('Mixed-') and not k.endswith('-D')),40)
        self.assertEqual(sum(k.startswith('Pilot') for k in tasks),9)
        self.assertEqual(len({s['seed'] for s in tasks.values()}),len(tasks))
        for name,spec in tasks.items():
            self.assertEqual(spec['ranks'],4 if spec.get('cpu') else 8)
            text=(self.inputs/(spec['system']+'.dat')).read_text()
            for phase,idx,label in schedule(spec):
                mode,data,env=prepare(text,spec['cases'][label],phase,spec.get('cpu'))
                self.assertIn('scf.Mixing.Type rmm-diisk',data)
                if 'Native' in name:
                    self.assertIn('scf.gemmul8.enable off',data)
                    self.assertEqual(env,{'OPENMX_EIGEN_REFINE':'0','OPENMX_CUSOLVER_EMULATION':'0'})
                if 'Mixed' in name:
                    self.assertEqual(env,{'OPENMX_EIGEN_REFINE_PRODUCTS':'5'})

    def test_spin_design(self):
        tasks=dict(iron(self.inputs))
        self.assertEqual(sum(len(list(schedule(t))) for t in tasks.values()),49)
        text=(self.inputs/(FE+'.dat')).read_text()
        for name,t in tasks.items():
            for phase,idx,label in schedule(t):
                mode,data,env=prepare(text,t['cases'][label],phase,False)
                self.assertEqual('scf.Adaptive.Trace on' in data,name=='Iron-D')
                self.assertEqual('scf.Mixing.EveryPulay 2' in data,label=='A2')
                self.assertEqual('scf.Adaptive.Width none' in data,label=='NS')
                self.assertEqual(env['OPENMX_EIGEN_REFINE'],'0')

    def test_spin_decomposition(self):
        part = dict(spin_norm='9',charge='3e-8',magnetic='4e-8',total='5e-8')
        event = dict(spin_norm=part,NormRD='0.000000050000')
        self.assertAlmostEqual(spin_component('NS',9,event)['magnetic_fraction_sq'],.64)
        for key,value in [('spin_norm','8'),('charge','1e-8'),('total','5e-5'),('magnetic','nan')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                spin_component('NS',9,dict(event,spin_norm={**part,key:value}))
        with self.assertRaises(ValueError):
            spin_component('NS',9,dict(event,NormRD='0.000000051000'))

    def test_input_geometry(self):
        for s in SYSTEMS:
            self.assertAlmostEqual(FACTORS[s],kerker_factor((self.inputs/(s+'.dat')).read_text()),places=11)
        data=list(registrations())
        self.assertEqual([sum(k==g for k,_,_ in data) for g in ('metal','variant','control','slab','panel')],
                         [7,3,2,1,16])
        for k,name,text in data:
            self.assertEqual(text,(self.inputs/(name+'.dat')).read_text())
            shape=geometry(text)
            if name.startswith('Na54'):
                self.assertEqual((shape['model_electrons'],shape['electrons']),(54,486))
            if name.startswith('Cu27'):
                self.assertAlmostEqual(shape['S_FE'],.87818,places=4)

    def test_history_selection(self):
        samples=[dict(label=f'A{n}',history=n,phase='diag',N6=22 if n!=9 else None)
                 for n in HISTORIES]
        samples.extend(dict(label=f'NS{n}',history=n,phase=phase,r=.5,N6=12)
                       for n in HISTORIES for phase in ('diag','t1','t2'))
        extras=[dict(label='Half',history=7,phase='diag',N6=22)]
        self.assertEqual(select_control(samples,extras,FACTORS[AL])['label'],'A7')
        extras[0]['N6']=20
        better=select_control(samples,extras,FACTORS[AL])
        self.assertEqual(better['label'],'Half')
        self.assertEqual(better['normal']['scf.Kerker.factor'],FACTORS[AL]*.5)

    def test_censoring_and_signs(self):
        self.assertIsNone(residual_change(None,15))
        self.assertIsNone(residual_change(15,None))
        self.assertEqual(residual_change(16,19),3)
        signs=sign_test([-1]*9+[1,None,0])
        self.assertEqual((signs['tied'],signs['missing']),(1,1))
        self.assertAlmostEqual(signs['p'],.021484375)

    def test_repeatability_counts_warmup_and_misses(self):
        row={'class':'Mixed','system':AL,'label':'A','standard':True,
             'session':'s1','input.dat_sha256':'hash','accepted':True,'converged':True,
             'scf_ok':True,'N5':17,'N6':18,'N8':None,'steps':24,'M':22,'F':2,
             'last_residual':1.1e-7}
        rows=[dict(row,phase='warm'),dict(row,phase='t1',N6=None,session='s2'),
              dict(row,phase='diag',standard=False,N8=31)]
        result,=repeatability(rows)
        self.assertEqual((result['starts'],result['trials']),(2,2))
        self.assertEqual(result['N5_repeat'],'same')
        self.assertEqual(result['N6_repeat'],'changed')
        self.assertEqual((result['N6'],result['N6_missed']),('18/NA',1))
        self.assertEqual((result['N8_repeat'],result['N8_missed']),('missed',2))
        rows[1]['input.dat_sha256']='other'
        with self.assertRaises(ValueError):
            list(repeatability(rows))

    def test_independent_pairing(self):
        one_start=dict(spec={'seed':1,'rounds':['warm','t1']},environment={},
                       binary='bin',libraries={},materials={})
        meta={'s1':one_start,'s2':dict(one_start,spec={'seed':2,'rounds':['warm','t1','diag']})}
        rows=[dict(session=tag,phase=phase,label=k,timed=phase=='t1')
              for tag,m in meta.items() for phase in m['spec']['rounds'] for k in ('A','NS')]
        self.assertEqual(len(paired(rows,meta)),2)
        with self.assertRaises(ValueError):
            paired(rows+[dict(session='s1',phase='t2',label='NS',timed=True)],meta)
        meta['s2']['binary']='changed'
        with self.assertRaises(ValueError):
            paired(rows,meta)

    def test_accuracy_includes_failures_without_imputing_absent_stress(self):
        row={'class':'PilotDNA','session':'s','job':'warm-A','standard':True,
             'accepted':True,'converged':True,'accurate':True,'scf_ok':True,
             'delta':dict(force=1e-8,stress=None)}
        bad=dict(row,job='t1-A',converged=False,accepted=False,scf_ok=False,
                 accurate=False,delta=dict(force=2e-5,stress=None))
        result,=accuracy([row,bad,dict(row,standard=False)])
        self.assertEqual((result['trials'],result['converged']),(2,1))
        self.assertEqual((result['force_job'],result['force_failed']),('s/t1-A',1))
        self.assertEqual(result['stress_n'],0)
        self.assertNotIn('stress_max',result)

    def test_regression_and_printed_zero(self):
        seq=[.1,1.e-3,1.e-4,0.,1.e-6,1.e-7]
        d=metrics(seq,1)
        self.assertEqual([d[k] for k in ('N5','N6','N8','points')],[4,4,4,4])
        self.assertAlmostEqual(d['r'],1.)
        self.assertIsNone(metrics(seq,2)['r'])
        self.assertIsNone(metrics(seq[:3],1)['N6'])
        with self.assertRaises(ValueError):
            metrics([.1,float('nan')],1)

    def test_precision_interaction_common_window(self):
        probes, steps = [], {}
        for mode in ('Native','Mixed'):
            for label in ('A','NS'):
                rate = 1 if label=='A' else 2 if mode=='Native' else 4
                probes.append(dict(system=AL,precision=mode,label=label,start=2,
                                   session=mode,job=label))
                steps[mode,label] = [dict(NormRD=10.**(-i*rate)) for i in range(7)]
        steps['Mixed','NS'][-1]['NormRD']=1.
        result = matched_rates(probes,steps,6)
        self.assertEqual([result['first'],result['end'],result['Mixed_NS_points']],[3,6,4])
        self.assertAlmostEqual(result['interaction'],.3010299956639812)
        self.assertNotIn('interaction',matched_rates(probes,steps,5))
        with self.assertRaises(ValueError):
            matched_rates(probes[:-1],steps,6)

    def test_strength_selection(self):
        samples={s:[dict(label=k,N6=12,phase='diag') for k in ('A',*STRENGTHS)] for s in GRID}
        first={r['label']:r for r in samples[AL]}
        get=lambda raw,tag:samples[tag[len('Sweep-'):]]
        with patch('plan_scf_v10.get_rows',get):
            first['thermal']['N6']=9
            self.assertEqual(choose_strength(None)['selected'],'free')
            first['thermal']['N6']=8
            self.assertEqual(choose_strength(None)['selected'],'thermal')
            first['thermal']['N6']=None
            self.assertEqual(choose_strength(None)['selected'],'free')
            for row in first.values():
                row['N6']=None
            self.assertIsNone(choose_strength(None)['selected'])

    def test_decision_evidence(self):
        text=(self.inputs/(AL+'.dat')).read_text()
        s=dict(geometry(text),thermal=1.2,rule=1,decided=1,votes=0,selected=1,applied=5,
               evaluations=1,grid_minima=1)
        data=dict(screening=s,system=AL,pulay=0)
        opts={'scf.adaptive.screening.rule':'on','scf.adaptive.screening.freeelectron':'on'}
        check_screening(data,opts,text)
        for field,value in [('grid_minima',2),('evaluations',2),('thermal',0.),('S_FE',.7),('votes',1)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                check_screening(dict(data,screening={**s,field:value}),opts,text)

    def test_workspace_warning(self):
        warning=('GEMMul8 workspace fallback by free memory reserve policy; need 256.000 MiB, '
                 'CUDA free 581.250 MiB / total 15833.812 MiB, reserve 1536.000 MiB\n')
        status=memory_report('<Band_DFT_Col> GPU device 0: 2 k-owner rank(s), '
                             'GPU concurrency=1, turn group=1, free=10.207 GiB\n'
                             +warning+warning.replace('581.250','280.0'))
        self.assertEqual(status['band_concurrency'],'1')
        self.assertEqual(status['workspace_warnings'],2)
        self.assertEqual(status['min_fallback_free_MiB'],280.)

    def test_control_spectrum(self):
        block='   kloop={}\n    1   -0.05   -0.05\n    2    0.05    0.05\n'
        text='Chemical Potential (Hartree) = 0.0\n'+''.join(block.format(i) for i in range(8))
        d=control_spectrum(text,2,600.,1.e3)
        self.assertAlmostEqual(d['gap_meV'],2721.13845)
        self.assertAlmostEqual(d['electrons'],2.)
        self.assertLess(d['final_k2'],1.e-8)
        with self.assertRaises(ValueError):
            control_spectrum(text+block.format(8),2,600.,1.e3)
        with self.assertRaises(ValueError):
            control_spectrum(text.replace('= 0.0','= 0.05'),2,600.,1.e3)

    def test_rank_replay(self):
        env=dict(OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 OMP_DYNAMIC='FALSE',SCF_SPLIT_HOST='1')
        s=dict(spec=dict(ranks=8,small=False),environment=env,binary='exe',libraries={'lib.so':'core'})
        rows=[dict(rank_proof=8,rank_settings=[[str(i),f'{i},{i+18}','2','1'] for i in range(8)])]
        bins={'bin/v10b/openmx':'exe','bin/v10b/lib/lib.so':'core'}
        check_launch('Sweep-'+AL,s,rows,bins)
        with self.assertRaises(ValueError):
            check_launch('Native-'+AL,s,rows,bins)
        with self.assertRaises(ValueError):
            check_launch('Sweep-'+AL,dict(s,binary='other'),rows,bins)
        limited=dict(s,spec=dict(s['spec'],concurrent_k=1),
                     environment=dict(env,OPENMX_BAND_GPU_MAX_CONCURRENT_K='1'))
        with self.assertRaises(ValueError):
            check_launch('Sweep-'+AL,limited,rows,bins)
        for rank in rows[0]['rank_settings']:
            rank.extend(['auto','auto','5','auto','1'])
        check_launch('Sweep-'+AL,limited,rows,bins)
        rows[0]['rank_settings'][0][-1]='2'
        with self.assertRaises(ValueError):
            check_launch('Sweep-'+AL,limited,rows,bins)
        rows[0]['rank_settings'][7][1]='8,9'
        with self.assertRaises(ValueError):
            check_launch('Sweep-'+AL,s,rows,bins)

    def test_power_design(self):
        # The DNA table uses a two-sided alpha of 0.025 and 0.10% mean delay.
        for sd,n in [(.4,31),(.25,14),(.15,7),(.105,5)]:
            x=sd*(1.5**.5)
            result=power_design([-x,0,0,x],100,True)
            self.assertAlmostEqual(result['sd_s'],sd)
            self.assertEqual(result['planned'],n)
        self.assertTrue(power_design([-2,0,2],40)['hold'])
        self.assertTrue(power_design([-2,0,0,2],500,True)['hold'])
        self.assertFalse(power_design([-.5,0,0,.5],500,True)['hold'])

    def test_timing_contrasts_use_candidate_minus_control(self):
        baseline=dict(session='pilot',index=1,label='A',wall_s=500.,diagonalization_s=365.,
                      mixing_s=36.,accepted=True,last_residual=6.4e-10,steps=52)
        auto=dict(baseline,index=0,label='V7',wall_s=498.,diagonalization_s=362.,
                  mixing_s=36.25,votes=4,selected_step=26)
        result,=dna_contrasts([(baseline,auto)])
        self.assertEqual(result['first_arm'],'V7')
        self.assertEqual((result['delta_s'],result['mixing_delta_s'],result['diag_delta_s']),
                         (-2.,.25,-3.))
        self.assertEqual((result['outside_diag_delta_s'],result['outside_both_delta_s']),(1.,.75))


if __name__=='__main__':
    unittest.main()
