#!/usr/bin/env python3
"""Final-energy parsing must also cover Cluster-LNO and multi-step outputs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_gpu_suites import read_output
from run_gpu_suites import read_result_rows
from benchmark_adaptive_scf import diagnostics, differences, populations, summarize, LIMIT
from benchmark_scf_v3 import cases, shared_fp64
from benchmark_scf_v10 import metrics, prepare, schedule
from calibrate_scf_oa import calibrate, keywords, forecast
from summarize_scf_v3 import compare, interval, ratio_interval, read_sessions
from report_scf_v7 import (autopath_evidence, counts, dna_probe, expected_order, fft_grid,
                           pack, physics_reference, product_path, route, stop_record, update_difference)
from diagnose_scf_v7 import bound, factorial, secants, summaries, thermal_bounds, window_result
from scan_scf_autopath import candidates, choose, midpoints, regret
from validate_scf_v7 import holm, sample_size, validate
from run_scf_width import comparison, check_nominal
from run_scf_checkpoint import compare_replay, read_trace, shadow_test


class SuiteOutputTest(unittest.TestCase):
    def test_scf_residual_metrics(self):
        # Keep the original iteration numbers across printed zeros.
        m=metrics([1.,1.,1.e-5,0.,1.e-7,1.e-8,1.e-9],2)
        self.assertEqual((m['N5'],m['N6'],m['N8'],m['points']),(3,4,4,4))
        self.assertAlmostEqual(m['r'],1.)
        self.assertIsNone(metrics([.5]*9,5)['N6'])
        self.assertIsNone(metrics([.5]*8,5)['r'])
        self.assertEqual(metrics([1.,1.e-6,1.e-7,1.e-8,1.e-12],1)['points'],4)
        for norms in ([],[float('nan')],[float('inf')],[-1.]):
            with self.assertRaises(ValueError):
                metrics(norms,0)

    def test_scf_prospective_diagnostic(self):
        spec=dict(rounds=['warm','t1','diag'],cases={'A':{},'B':{}},seed=4)
        self.assertEqual(list(schedule(spec)),list(schedule(spec)))
        self.assertEqual(len(list(schedule(spec))),6)
        data='System.Name probe\nscf.maxIter 90\nscf.criterion 1e-10\n'
        mode,text,env=prepare(data,dict(base='NS',fp64=True),'diag',False)
        self.assertEqual(mode,'mixing')
        self.assertIn('scf.criterion 1e-14\n',text)
        self.assertIn('scf.maxIter 60\n',text)
        self.assertNotIn('scf.maxIter 90',text)
        self.assertIn('scf.Adaptive.Width none',text)
        self.assertIn('scf.fp32.enable off',text)
        self.assertEqual(env,{'OPENMX_EIGEN_REFINE':'0','OPENMX_CUSOLVER_EMULATION':'0'})
        log='<scf_screen> rule=1 decided=1 selected=0 grid_minima=1 votes=0\n'
        self.assertEqual(diagnostics(log,12)['controller_payload_B'],12)

    def read(self, energies, trajectory=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.out"
            path.write_text(energies + """
Num.Grid1. 32
Num.Grid2. 40
Num.Grid3. 48
<coordinates.forces
1
1 Si 0.1 0.2 0.3 -0.4 0.5 -0.6
coordinates.forces>
""")
            if trajectory is not None:
                path.with_suffix(".md").write_text(trajectory)
            return read_output(path, require_converged=trajectory is not None)

    def test_native_progress_during_report_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "runtest.result"
            stage = report.with_name("runtest.result.tmp")
            row = " 1 a.dat Elapsed time(s)= 1.20  diff Utot= 0.1  diff Force= 0.2\n"
            self.assertEqual(read_result_rows(report), {})
            report.write_text(row.replace("1.20", "4.20"))
            stage.write_text(row + " 2 b.dat Elapsed time(s)= 2.0 diff Utot= 0 diff Force= 1")
            self.assertEqual(read_result_rows(report), {1: (1.2, 0.1, 0.2)})
            stage.write_text(row + row.replace("1 a.dat", "2 b.dat"))
            stage.replace(report)
            self.assertEqual(read_result_rows(report), {1: (1.2, 0.1, 0.2), 2: (1.2, 0.1, 0.2)})

    def test_summary_wins_over_iteration_energy(self):
        energy, atoms, forces, grids = self.read("Utot = -1.0\nUtot. -2.5\nUtot = -3.0\n")
        self.assertEqual(energy, -2.5)
        self.assertEqual(atoms, [(1, "Si", 0.1, 0.2, 0.3)])
        self.assertEqual(forces, [-0.4, 0.5, -0.6])
        self.assertEqual(grids, (32, 40, 48))

    def test_last_cluster_lno_md_step(self):
        self.assertEqual(self.read("  Utot = -1.0\n  Utot    = -2.75e1\n")[0], -27.5)

    def test_last_summary_matches_last_force_block(self):
        first = "Utot. -1.0\n<coordinates.forces\n1\n1 Si 0 0 0 9 9 9\ncoordinates.forces>\n"
        energy, _, forces, _ = self.read(first + "Utot. -2.0\n")
        self.assertEqual(energy, -2.0)
        self.assertEqual(forces, [-0.4, 0.5, -0.6])

    def test_convergence_required_for_each_step(self):
        energies = "Utot. -1.0\nUtot. -2.0\n"
        frame = "1\n time= 0.0 (fs) scf_conv=1\nSi 0 0 0\n"
        self.assertEqual(self.read(energies, frame * 2)[0], -2.0)
        for invalid in ("", frame, frame.replace("=1", "=0") + frame, frame + "1\n scf_conv=1\n",
                        frame + frame.replace("scf_conv=1", "")):
            with self.subTest(trajectory=invalid), self.assertRaises(ValueError):
                self.read(energies, invalid)

    def test_missing_energy(self):
        with self.assertRaisesRegex(ValueError, "Missing total energy"):
            self.read("Uele = -4.0\n")

    def test_nonfinite_energy_is_rejected(self):
        for energy in ("Utot. nan\n", "Utot = inf\n"):
            with self.subTest(energy=energy), self.assertRaisesRegex(ValueError, "nonfinite"):
                self.read(energy)


class AdaptiveOutputTest(unittest.TestCase):
    def test_angular_wrap_and_orbital_occupations(self):
        result = populations("""Total spin moment (muB) 1 Angles (Deg) 90 -180
                 Up Down Sum Diff theta phi
             1 Fe 8.5 7.5 16 1 90 180
             Sum of MulP: up = 8.5 down = 7.5
             total= 16 ideal(neutral)= 16
             Occupation Number in LDA+U
             Sum of occupancy numbers = 16.0
        """, [(1, "Fe")])
        self.assertAlmostEqual(result["total_spin"][0], -1.0)
        self.assertAlmostEqual(result["spins"][0][1], result["total_spin"][1])
        self.assertEqual(result["site_occupation"], [16.0])

    def test_counters_and_prediction(self):
        d = diagnostics("""<adaptive_scf> requested=sequential active=sequential mixing_method=4 oa_eligible=1
<adaptive_scf> mix=K step=3 r=1 prior_q=0 alpha0=0.5 alpha=0.1 fallback=0
<adaptive_scf> mix=K step=4 r=0.5 prior_q=0.25 alpha0=0.5 alpha=0.5 fallback=1
<adaptive_scf> inspect=4 solves=4 warm=2 once=2 twice=1 added=1 local_fp64=1 global_fp64=1 check_rank_s=0.2
""", 4)
        self.assertEqual((d["predictions"], d["changed"], d["guards"]), (1, 1, 1))
        self.assertEqual(d["median_abs_log2_error"], 1.0)
        self.assertEqual((d["once"], d["twice"], d["added"], d["global_fp64"]), (2, 1, 1, 1))
        self.assertEqual(d["controller_collectives"], 2 + 4 * 2 + 1)
        self.assertEqual(d["controller_payload_B"], 2 * 64 + 4 * (24 + 5) * 8 + 4)

    def test_communication_distinguishes_monitoring_and_mixing(self):
        h = diagnostics("""<adaptive_scf> requested=sequential active=mixing mixing_method=6 oa_eligible=0
<adaptive_scf> mix=H step=6 r=0.3 prior_q=0 alpha0=1 alpha=0.5 fallback=0
""", 6)
        self.assertEqual((h['controller_collectives'], h['controller_payload_B']), (1, 364 * 8))
        d = diagnostics('<adaptive_scf> requested=diagnostic active=diagnostic mixing_method=4 oa_eligible=1', 3)
        self.assertEqual((d['controller_collectives'], d['controller_payload_B']), (3, 24 * 8 * 3))
        self.assertEqual(diagnostics('', 5)['controller_payload_B'], 0)

    def test_every_checked_solve_must_be_accounted_for(self):
        with self.assertRaisesRegex(ValueError, 'inconsistent eigensolver'):
            diagnostics('<adaptive_scf> inspect=4 solves=4 warm=0 once=2 twice=1 added=1 '
                        'local_fp64=0 global_fp64=0 check_rank_s=0.2')

    def test_retries_cannot_advance_the_same_history_twice(self):
        with self.assertRaisesRegex(ValueError, 'repeated Pulay'):
            diagnostics('<adaptive_scf> mix=V step=3 r=1 prior_q=0 alpha0=0.5 alpha=0.1 fallback=0\n' * 2)

    def test_speed_excludes_bad_samples_and_bad_references(self):
        row = dict(energy=-10., force=[0., 0., 0.], stress=[], electrons=2., potential=0.,
                   total_spin=[0., 0., 0.], spins=[[0., 0., 0.]], site_occupation=[],
                   occupation_eigenvalue=[], grid=(2, 2, 2), atoms=[(1, 'He')], converged=True,
                   active='off', wall_s=4., steps=3)
        modes = ['fp64', 'baseline', 'mixing']
        rows = [dict(row, mode=m, round=i) for m in modes for i in range(-1, 5)]
        for r in rows[-6:]:
            r.update(active='mixing', changed=1, wall_s=2.)
        rows[-6]['converged'] = False  # Unmeasured warmup.
        pilot = [r for r in rows if r['round'] < 4]
        self.assertNotIn('speedup', summarize(pilot, modes, 4)['mixing'])
        self.assertEqual(summarize(rows, modes, 5)['mixing']['speedup'], 2.)
        for bad in (dict(energy=-11.), dict(force=[0., 0., 1.]), dict(stress=[0.]),
                    dict(converged=False), dict(grid=(1, 1, 1)), dict(spins=[[0., 1., 0.]]),
                    dict(active='off'), dict(changed=0)):
            batch = rows[:-1] + [dict(rows[-1], **bad)]
            self.assertNotIn('speedup', summarize(batch, modes, 5)['mixing'])
        rows[1]['converged'] = False
        self.assertNotIn('speedup', summarize(rows, modes, 5)['mixing'])


class AdaptiveV3Test(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('scipy'),'inference requires SciPy')
    def test_power_uses_independent_startups(self):
        # Reproduce the independent-startup estimates in plan v7, p.22.
        self.assertIsNone(sample_size(0,.005))
        for sd,half,one in [(.002245,4,3),(.005765,13,5),(.093187,2729,684)]:
            self.assertEqual(sample_size(sd,.005),half)
            self.assertEqual(sample_size(sd,.01),one)

    @unittest.skipUnless(importlib.util.find_spec('scipy'),'inference requires SciPy')
    def test_disjoint_mps_samples_and_noninferiority(self):
        def pair(root,name,control,candidate,mode):
            t=100.0+int(name[-1])*.001
            return name,{},dict(session=name,n=1,control_s=[100.],candidate_s=[t],accepted=1,
                                delayed=0,peak_MiB=1)
        comparison=dict(name='cell',control='A5',candidate='Auto5',goal='noninferiority',
                        pilot=['P1','P2','P3'],validation=['V1','V2','V3','V4'],required=4)
        with tempfile.TemporaryDirectory() as tmp, patch('validate_scf_v7.paired',side_effect=pair):
            plan=Path(tmp)/'spec.json'
            def measure(**changes):
                plan.write_text(json.dumps([dict(comparison,**changes)]))
                return validate(Path(tmp),plan,False)[0]
            r=measure()
            self.assertGreater(r['delta_s'],0)  # Slower yet within the 0.5% margin.
            self.assertTrue(r['pass'])
            self.assertFalse(measure(required=5)['pass'])
            self.assertFalse(measure(goal='speed',effect=.05)['pass'])
            for overlap in [['P1','V1','V2'],['V1','V1','V2']]:
                with self.assertRaises(ValueError):
                    measure(validation=overlap)

    def test_cross_build_comparison_requires_explicit_roles(self):
        meta=dict(reference='fp64',single_reference=True,baseline='main',candidate='test',
                  cases=['baseline9','Auto5L9'],warmup=1,repeats=2,seed=7,
                  settings=dict(baseline9='',Auto5L9='scf.Adaptive.AutoPath on\n',fp64=''))
        with self.assertRaisesRegex(ValueError,'single-build'):
            list(expected_order(meta))
        meta.update(compare_baseline=True,executables=dict(baseline9='baseline',fp64='baseline',
                                                           Auto5L9='candidate'))
        self.assertEqual(len(list(expected_order(meta))),7)
        meta['executables']['baseline9']='candidate'
        with self.assertRaisesRegex(ValueError,'cross-build'):
            list(expected_order(meta))

    def test_native_reference_is_verified_and_never_counted_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'Cost'
            source.mkdir()
            text='scf.fp32.enable off\nscf.gemmul8.enable off\n'
            meta=dict(reference='fp64',single_reference=True,baseline='binary',candidate='binary',
                      baseline_libraries={},candidate_libraries={},sha256='probe',ranks=2,threads=2,
                      launcher={},limits=LIMIT,materials={'PAO/C.pao':'hash'},
                      case_environment={'fp64':dict(OPENMX_EIGEN_REFINE='0',OPENMX_CUSOLVER_EMULATION='0')},
                      environment={'CUDA_MPS_PIPE_DIRECTORY':'one'},seed=1,cases=['A5','Auto5'],warmup=1,repeats=1)
            ref=dict(label='fp64',accepted=True,converged=True,fp32_solve=False,products=0,
                     band_gpu=True,mixing='rmm-diisk',input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                     log_sha256='log',energy=-1.)
            (source/'metadata.json').write_text(json.dumps(meta))
            pack(source/'runs.json.gz',[ref])
            pack(source/'inputs.json.gz',dict(fp64=text))
            self.assertEqual(len(list(expected_order(meta))),5)
            meta['environment']['CUDA_MPS_PIPE_DIRECTORY']='two'
            _,meta['shared_fp64']=shared_fp64(source,meta,text)
            target=Path(tmp)/'V01'
            self.assertEqual(physics_reference(target,meta,[]),ref)
            order=list(expected_order(meta))
            self.assertEqual(len(order),4)
            self.assertNotIn('fp64',[label for _,_,label in order])
            for changed in [dict(materials={'PAO/C.pao':'new'}),dict(ranks=1),dict(candidate='new'),
                            dict(environment={'OMP_DYNAMIC':'TRUE'}),dict(sha256='other')]:
                with self.assertRaises(ValueError):
                    shared_fp64(source,dict(meta,**changed),text)
            with self.assertRaises(ValueError):
                shared_fp64(source,meta,text+'changed')
            pack(source/'runs.json.gz',[dict(ref,energy=0.)])
            with self.assertRaises(ValueError):
                physics_reference(target,meta,[])

    def test_projection_uses_post_rr_only_in_its_own_domain(self):
        sample = dict(n=80, m=15, products=7, path=0, beta=40., warm=1, sampled=1, completed=2,
                      post1=1.e-8, post=1.e-11, pre1=1., a=2., tau=8.e-8,
                      sr=1, projection_s=.01, b0=.001, centered=.0001)
        report = calibrate([sample]*100)
        group = report[0]
        self.assertEqual(group['pre_vs_post'],100)
        self.assertEqual(group['fits']['raw2']['selected'],100)
        model = group['fits']['raw2']['model']
        self.assertAlmostEqual(forecast(sample,model),sample['post1'],places=14)
        for k,v in [('b0',1.),('path',2),('products',5),('n',81),('beta',41.)]:
            self.assertEqual(forecast(dict(sample,**{k:v}),model),float('inf'))
        self.assertIn('WarmModel',keywords(report,7,'raw',0))
        self.assertNotIn('ColdModel',keywords(report,7,'raw',0))
        self.assertFalse(keywords(report,5,'raw',0))
        for batch in ([sample]*99,[sample]*100+[dict(sample,sampled=-1)]):
            self.assertFalse(keywords(calibrate(batch),7,'raw',0))

    def test_matrix(self):
        options = cases()
        for p in (7,5):
            for letter,policy in zip('ABCDEF', ['legacy']*2+['checked2']*2+['projected']*2):
                case = options[f'{letter}{p}']
                self.assertEqual(case.products,p)
                self.assertIn('OASelection '+policy,case.settings([], 'raw',0))
        text='scf.Mixing.History 7\n'
        self.assertEqual(options['A7'].input(text),text)
        self.assertEqual(options['L9-7'].input(text),'scf.Mixing.History 9\n')
        for mode in ('baseline','fp64'):
            control = options[mode+'P2']
            self.assertEqual(control.mode, mode)
            self.assertEqual(control.input(text+'scf.Mixing.EveryPulay 1\n'),
                             text+'scf.Mixing.EveryPulay 2\n')
            with self.assertRaisesRegex(ValueError,'EveryPulay'):
                control.input(text)

    def test_autopath_inputs(self):
        text=(Path(__file__).resolve().parents[1]/'benchmarks/inputs/cghelgeo.dat').read_text()
        clean=dna_probe(text)
        self.assertIn('scf.Mixing.Type rmm-diisk\n',clean)
        self.assertNotIn('scf.eigen.lib',clean)
        self.assertNotIn('DATA.PATH',clean)
        with self.assertRaises(ValueError):
            dna_probe(text+'\nscf.Adaptive off\n')
        self.assertEqual(counts(dict(steps=57,first=56)),(55,2))
        self.assertEqual(counts(dict(steps=50,first=None)),(None,None))
        with self.assertRaises(ValueError):
            counts(dict(steps=57,first=58))
        table=cases()
        for k in ['N0','NS','First','Later','Shadow5','Auto5','Single5','Dry5']:
            self.assertEqual(table[k].mode,'mixing')
            self.assertEqual(table[k].environment(),{'OPENMX_EIGEN_REFINE_PRODUCTS':'5'})
            settings=table[k].settings([], 'raw',0)
            self.assertEqual('ChargeScreening on' in settings,k in ['NS','Shadow5','Auto5','Single5'])
            self.assertEqual('Width none' in settings,k in ['N0','NS'])
            self.assertNotIn('Confirm',settings)
        self.assertEqual(table['K0S-L9'].history,9)
        self.assertIn('ReleaseRatio 1\n',table['B5R1'].extra)
        for name in ('A5V','Auto5V','K0S-5V','Shadow5V'):
            data=table[name].settings([], 'raw',0)
            self.assertEqual(data.count('VerifyUpdate on'),1)
            self.assertEqual(data.count('Trace on'),1)

    def test_autopath_observations(self):
        self.assertEqual(list(midpoints([0, .01, .01, 1])),[.005,.1])
        obs=[dict(S=.75,derivative=2,rho=1,valid=1,B=1)]*4
        self.assertEqual(choose(obs,.5,.7),('K0S',3))
        self.assertEqual(choose(obs,.5,.8),('K0',3))
        self.assertEqual(choose(obs,.8,.9),('A',3))
        self.assertEqual(choose([dict(r,rho=1.41) for r in obs],.5,.7),('A',4))
        self.assertEqual(choose([obs[0],dict(obs[1],valid=0),*obs[2:]],.5,.7),('A',4))

    def test_startup_multiplicity(self):
        self.assertEqual(holm([.04,.01,.08]),[.08,.03,.08])
        self.assertEqual(holm([.04,.03,.9]),[.09,.09,.9])

    def test_factorial(self):
        rows=[dict(session='x',phase='timed',label=label,accepted=True,band_diisk=True,
                   product_path='4',round=0,changed=0,screened=0,wall_s=t,steps=t)
              for label,t in zip(('A5','B5','N0','NS','K0S-5'),(29,27,30,21,22))]
        result,=factorial(rows)
        self.assertEqual((result['interaction_steps'],result['width_screened_wall_s']),(4,1))
        rows[1]['accepted']=False
        self.assertNotIn('interaction_steps',next(factorial(rows)))
        rows[1]['accepted']=True
        rows[1]['product_path']='5'
        self.assertFalse(next(factorial(rows))['eligible'])
        rows[1]['product_path']='4'
        rows[2]['changed']=1
        with self.assertRaises(ValueError):
            next(factorial(rows))

    def test_thermal_omission(self):
        self.assertEqual(thermal_bounds(dict(d2t=0)),{})
        result=thermal_bounds(dict(dt=11,d2t=10,omitted=.001))
        self.assertAlmostEqual(result['rho_max']-result['rho_min'],result['rho_width'])
        for ratio in (0,.25,1,1.4,2):
            exact=(11+ratio*.0009)/(10+.0009)
            self.assertLessEqual(result['rho_min'],exact)
            self.assertGreaterEqual(result['rho_max'],exact)

    def test_logged_window(self):
        settings={'scf.adaptive.autopath.s1':'.1','scf.adaptive.autopath.s2':'.6'}
        def sample(i):
            return dict(autopath=dict(B='0.1',S='.8',rho='1.2',valid='1',derivative='1.5',
                                      opportunities=str(i),veto='0'),pulay=dict(rows='4'),
                        path=dict(locked=str(int(i==3)),selected='K0' if i==3 else 'A',
                                  reason='selected' if i==3 else 'pending'))
        events=[{},sample(1),sample(2),sample(3)]
        self.assertEqual(window_result(events,settings)['lock'],4)
        settings['scf.adaptive.chargescreening']='on'
        with self.assertRaisesRegex(ValueError,'reconstructed'):
            window_result(events,settings)
        events[-1]['path']['selected']='K0S'
        self.assertEqual(window_result(events,settings)['decision'],'K0S')

    def test_products_and_mixing_scope_are_independent(self):
        small=dict(label='A5',products=5,four=42,five=0,seven=0,activated=False)
        self.assertEqual(product_path(small),'4')
        self.assertEqual(product_path(dict(small,five=2,activated=True)),'4+5')
        self.assertEqual(product_path(dict(label='A5')),'uncounted')
        with self.assertRaises(ValueError):
            product_path(dict(small,seven=1))
        row=dict(small,wall_s=10,accepted=True,band_diisk=True,round=0,out_of_scope=True)
        self.assertEqual(regret({'A':[row],'K0':[dict(row,wall_s=11)],
                                 'K0S':[dict(row,band_diisk=False)]}),{'A':0,'K0':.1,'K0S':None})

    def test_calibration_robust_tie_break(self):
        # All choices yield A for rho > 1.4. Keep thresholds away from noisy samples.
        trace=[dict(S=s,derivative=1,rho=1.5,valid=1,B=.2) for s in (.2,.20001,.6,.95)]
        rows=candidates({'X':dict(prefix=trace,regret={'A':0,'K0':1,'K0S':1})})
        self.assertEqual(len(rows),1)
        self.assertGreater(rows[0]['margin'],.1)

    def test_completed_refinement_counts(self):
        step=dict.fromkeys(('four','five','seven','warm','corrections','failed','cold_retry','retry'),'0')
        self.assertFalse(route([dict(stop_end=step)],5)['activated'])
        self.assertNotIn('activated',route([{}],5))
        active=dict(step,five='4',corrections='8',warm='2')
        result=route([dict(stop_end=active,autopath=dict(response_sums='1',veto='0'),
                           path=dict(selected='K0S',fit='1',screen2='1.e-4')),
                      dict(stop_end=step,path=dict(selected='A',fit='0',screen2='0'))],5)
        self.assertTrue(result['activated'])
        self.assertEqual((result['five'],result['corrections'],result['warm']),(4,8,2))
        self.assertEqual((result['response_sums'],result['skipped'],result['screened']),(1,1,1))
        with self.assertRaisesRegex(ValueError,'unexpected product'):
            route([dict(stop_end=dict(active,seven='1'))],5)

    def test_reciprocal_release_bound(self):
        text='Num. of grids of a-, b-, and c-axes = 70, 80, 90\n'
        self.assertEqual(fft_grid(text*2),(70,80,90))
        with self.assertRaisesRegex(ValueError,'fixed FFT grid'):
            fft_grid(text+text.replace('70','75'))
        def event(r,b):
            return dict(step=dict(r=r),stop_end=dict(norm_after=b,scan_s=.125,response_sum_s=.03125))
        points=[event(1.,.25),event(.004,1e-4),event(.003,1e-6),event(.002,1e-6),
                event(.001,1e-3)]
        result=bound(points,64,1,.005)
        self.assertEqual(result['release'],2)
        self.assertEqual(result['eligible_steps'],'3 4')
        self.assertEqual(result['resume_steps'],'5')
        self.assertEqual(result['scan_in_window_s'],.25)
        self.assertEqual(result['sum_in_window_s'],.0625)
        self.assertEqual(bound(points,64,1,0)['eligible'],0)
        with self.assertRaisesRegex(ValueError,'exceeds'):
            bound([event(5.,1.)],64,1,.005)

    def test_mixed_density_checks(self):
        def event(density,rms):
            return dict(verify=dict(history=5,density=density,mixed_rms=rms,change_rms=rms))
        a=[{},event('same',1.),event('left',.125)]
        b=[{},event('same',1.),event('right',.25)]
        self.assertIsNone(update_difference(a,a)['first_density'])
        d=update_difference(a,b)
        self.assertEqual((d['first_density'],d['max_delta_change_rms']),(3,.125))

    def test_band_secants(self):
        trace=[{},dict(secants=dict(bands='0.25,13,0.5,4'+':0,0,0,0'*4))]
        bins=list(secants(trace))
        self.assertEqual((bins[0]['step'],bins[0]['band'],bins[0]['residual']),(2,'long',2))
        self.assertEqual((bins[0]['fit'],bins[0]['prior']),(52,2))
        self.assertIsNone(bins[1]['fit'])
        meta=dict(session='s',job='x',accepted=True)
        rows=list(summaries([dict(meta,**v) for v in bins]+[dict(meta,**dict(bins[0],fit=None,prior=99))]))
        self.assertEqual((rows[0]['samples'],rows[0]['resolved'],rows[0]['prior']),(2,1,2))
        self.assertIsNone(rows[1]['fit'])
        with self.assertRaisesRegex(ValueError,'incomplete'):
            list(secants([dict(secants=dict(bands='0,0,0,0'))]))

    def test_executed_automatic_path(self):
        config={'scf.adaptive.autopath':'on'}
        log='<adaptive_scf> autopath_updates=2 selected_step=2 retired_step=0 skipped=1 grid_minima=1\n'
        normal=dict(fit='0',applied='A',selected='A',screen2='0',reason='first')
        active=dict(fit='1',applied='K0',selected='K0',screen2='0',reason='selected')
        data=[dict(path=normal),dict(path=active)]
        result=autopath_evidence(log,data,config)
        self.assertEqual((result['first_fit'],result['chosen']),(2,'K0'))
        with self.assertRaisesRegex(ValueError,'inconsistent response'):
            autopath_evidence(log,[dict(path=dict(normal,fit='1')),data[1]],config)
        with self.assertRaisesRegex(ValueError,'permission'):
            autopath_evidence(log,[data[0],dict(path=dict(active,applied='K0S',selected='K0S'))],config)
        with self.assertRaisesRegex(ValueError,'unexpected'):
            autopath_evidence(log,data,{})
        shadow={'scf.adaptive.autopath':'shadow'}
        veto=dict(path=dict(normal,reason='disagreement'))
        self.assertEqual(autopath_evidence(log,[veto,data[1]],shadow)['disagreements'],1)
        with self.assertRaisesRegex(ValueError,'applied path'):
            autopath_evidence(log,[dict(path=dict(active,reason='disagreement')),data[1]],shadow)

    def test_scf_stop_record(self):
        line=('<DFT>  SCF unconverged after 90 steps (limit 90), residual 2.743101e-05, '
              'scf.criterion 1.000000e-10, |delta Uele| 1.290377e-08, scf.fp32.enable=on')
        row=dict(steps=90,converged=False)
        self.assertEqual(stop_record(line,row)['last_delta_Uele'],1.290377e-8)
        with self.assertRaisesRegex(ValueError,'inconsistent'):
            stop_record(line,dict(row,converged=True))
        with self.assertRaisesRegex(ValueError,'one SCF'):
            stop_record(line+'\n'+line,row)

    def test_json_reference_for_replay(self):
        raw=dict(atoms=[(1,'Si',.025,0,0)],grid=(70,70,70),energy=-1,potential=.1,electrons=4,
                 force=[0,0,0],stress=[],site_occupation=[],occupation_eigenvalue=[],
                 spins=[[0,0,0]],total_spin=[0,0,0])
        ref=json.loads(json.dumps(raw))
        self.assertEqual(differences(raw,ref)['force'],0)
        with self.assertRaises(ValueError):
            differences(dict(raw,grid=(70,70,71)),ref)
        ref['atoms'][0][2]+=.00001
        with self.assertRaises(ValueError):
            differences(raw,ref)

    def test_same_history_width_replay(self):
        def step(alpha,r):
            return dict(pulay=dict(alpha=alpha,history='3',rows='2',c='1,0',screen2='0'),
                        autopath=dict(alpha=alpha,alpha0='0.50000000000003',q0='1.0',r=r,q='0.9',
                                     derivative='1',dN='0',min_g2='1'),
                        step=dict(fallback='0',release='0'),grid=dict(low_n='0.01'),
                        stop_end=dict(norm_after='0.01',shift='0'),
                        decision=dict(band='-1',criterion='1e-7'))
        ref = {i:step('0.25','1.5' if i==3 else '0.8') for i in range(3,8)}
        test = {**ref,3:step('0.50000000000003','1.5'),4:step('0.25','1.0')}
        self.assertEqual(comparison(ref,ref,3,0)['observed_delta'],0)
        result = comparison(ref,test,3,1)
        self.assertTrue(result['predicted_5pct'])
        self.assertAlmostEqual(result['observed_delta'],-.2)
        test[3]['pulay']['c']='0,1'
        with self.assertRaisesRegex(ValueError,'pre-update c'):
            comparison(ref,test,3,1)

    def test_direct_native_mixing(self):
        direct=dict(pulay=dict(alpha='0.5'),stop_end=dict(norm_after='0.01'))
        held=dict(direct,step=dict(forced='1'))
        update=dict(density='12')
        check_nominal(held,direct,update,update)
        with self.assertRaisesRegex(ValueError,'estimator changed'):
            check_nominal(held,direct,update,dict(density='13'))
        with self.assertRaisesRegex(ValueError,'disabled'):
            check_nominal(held,held,update,update)

    def test_autopath_accounting(self):
        d=diagnostics("""<adaptive_scf> requested=mixing active=mixing mixing_method=4 oa_eligible=0
<adaptive_scf> mix=K step=3 r=1 prior_q=0 alpha0=0.5 alpha=0.1 fallback=0
<adaptive_scf> autopath_updates=5 selected_step=5 retired_step=6 skipped=4 grid_minima=1
""",7)
        self.assertEqual(d['controller_collectives'],7)
        self.assertEqual(d['controller_payload_B'],8*(8+25+1))
        with self.assertRaisesRegex(ValueError,'missing AutoPath'):
            diagnostics('<adaptive_scf> autopath_updates=2 selected_step=0 retired_step=0 skipped=0 grid_minima=1',2)

    def test_paired_startup_blocks(self):
        rows = [dict(group=i//5,pair=i,label=k,wall_s=t,steps=30,index=j,
                     converged=True,accepted=True)
                for i in range(30) for j,(k,t) in enumerate([('a',100.),('b',90.)])]
        self.assertEqual(interval({1:[-2,-2],2:[3,3]},count=500),[-2,3])
        self.assertIsNone(interval({1:[-3]*30}))
        self.assertIsNone(ratio_interval({1:[(1,2)]*30}))
        self.assertEqual(ratio_interval({1:[(10,9)]*6,2:[(2,3)]},count=500),[.9,1.5])
        self.assertTrue(compare(rows,'a','b')['eligible'])
        self.assertFalse(compare(rows[:-2],'a','b')['eligible'])
        with self.assertRaises(ValueError):
            compare(rows[:-1],'a','b')
        rows[-1]['wall_s']=400
        result=compare(rows,'a','b')
        self.assertEqual(result['slow'],1)
        self.assertFalse(result['eligible'])
        rows[-1]['accepted']=False
        self.assertNotIn('delta_s',compare(rows,'a','b'))

    def test_v3_reference_and_run_order(self):
        with tempfile.TemporaryDirectory() as parent:
            path=Path(parent)
            meta=dict(sha256='input',baseline='old',candidate='new',calibration=None,
                      ranks=4,threads=2,settings={},limits=LIMIT,cases=['baseline','A5'],
                      environment={'CUDA_MPS_PIPE_DIRECTORY':'test'},warmup=1,repeats=1,
                      command=['--single-reference'])
            (path/'metadata.json').write_text(json.dumps(meta))
            rows=[dict(round=r,index=i,label=label,accepted=True,converged=True,
                       delta=dict.fromkeys(LIMIT,0))
                  for r in (-1,0) for i,label in enumerate(
                      ['fp64','baseline','A5'] if r<0 else ['A5','baseline'])]
            def read(batch):
                (path/'runs.json').write_text(json.dumps(batch))
                return read_sessions([path])
            self.assertEqual([r['label'] for r in read(rows)],['A5','baseline'])
            with self.assertRaisesRegex(ValueError,'missing'):
                read(rows[1:])
            with self.assertRaisesRegex(ValueError,'missing'):
                read(rows+[rows[0]])
            with self.assertRaisesRegex(ValueError,'order'):
                read(rows[:-1]+[dict(rows[-1],index=0)])
            meta['reference']='K0R64'
            (path/'metadata.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'missing'):
                read(rows)
            rows[0]['label']='K0R64'
            self.assertEqual(read(rows)[0]['reference'],'K0R64')
            rows[-1]['delta']['force']=2*LIMIT['force']
            with self.assertRaisesRegex(ValueError,'acceptance'):
                read(rows)

    def test_full_range_magnetic_controls(self):
        table=cases()
        for k in ['K0','K1','K2','K1low','K2low']:
            native=table[k+'R64']
            mixed=table[k+'R']
            control=table[k]
            self.assertEqual(native.mode,'mixing')
            self.assertEqual(native.environment(),dict(OPENMX_CUSOLVER_EMULATION='0',
                                                       OPENMX_EIGEN_REFINE='0'))
            self.assertEqual(mixed.environment(),dict(OPENMX_EIGEN_REFINE_PRODUCTS='7'))
            self.assertEqual(table[k+'R-5'].environment(),dict(OPENMX_EIGEN_REFINE_PRODUCTS='5'))
            self.assertIn('ConfirmHorizon 2',table[k+'RH2'].settings([], 'raw',0))
            for suffix in ('S','RS','RS-5','RS64'):
                cfg = table[k+suffix].settings([], 'raw',0)
                self.assertIn('scf.Adaptive.ChargeScreening on',cfg)
                self.assertEqual('ReleaseRatio' in cfg,suffix.startswith('R'))
                self.assertEqual('fp32.enable off' in cfg,suffix.endswith('64'))
            self.assertNotIn('ChargeScreening',mixed.settings([], 'raw',0))
            self.assertNotIn('ReleaseRatio',control.settings([], 'raw',0))
            for c in (native,mixed):
                cfg=c.settings([], 'raw',0)
                self.assertIn('scf.Adaptive.ReleaseRatio 0\n',cfg)
                self.assertEqual('MagneticPrior 0.25' in cfg, k.endswith('low'))
                self.assertEqual('scf.fp32.enable off' in cfg,c.native)
                self.assertEqual('scf.gemmul8.enable off' in cfg,c.native)

    def test_trace_sites_and_moments(self):
        trace="""<scf_trace> begin=1 mixed=1
<scf_trace> total_moment=3.0 local=1,2
<scf_trace> decision=1 norm=0.5
<scf_trace> stop=1 site=decision in=1 out=0
<adaptive_scf> mix=K step=1 alpha=0.5
<scf_trace> forecast=1 horizon=2 requested=0
<scf_trace> stop=1 site=end in=0 out=0 norm_after=0.4
"""
        _,events=read_trace(trace)
        row=events[1]
        self.assertEqual(row['moments']['local'],'1,2')
        self.assertEqual(row['step']['alpha'],'0.5')
        self.assertEqual(row['forecast']['horizon'],'2')
        self.assertNotEqual(row['decision']['norm'],row['stop_end']['norm_after'])
        with self.assertRaisesRegex(ValueError,'missing'):
            read_trace(trace.replace('begin=1','begin=2'))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            read_trace(trace+trace)

    def test_checkpoint_preserves_decisions(self):
        def trace(energy, reserve=0):
            return {37: dict(begin=dict(start=0, usage=0),
                             decision=dict(norm_ok=1, energy_ok=0, band=energy, criterion=1.e-10),
                             stop_end=dict(out=0, reservation=reserve))}
        self.assertLess(compare_replay(trace(-10.),trace(-10.+1.e-13),36),1.e-10)
        with self.assertRaisesRegex(ValueError,'criterion'):
            compare_replay(trace(-10.),trace(-10.+1.e-9),36)
        with self.assertRaisesRegex(ValueError,'changed'):
            compare_replay(trace(-10.),trace(-10.,1),36)

    def test_same_input_is_insufficient_for_a_stop(self):
        def trace(fp64, energy):
            return {37: dict(begin=dict(start=37 if fp64 else 0, usage=3 if fp64 else 0),
                             decision=dict(prev=-10., band=energy, norm=1.e-13,
                                           norm_ok=1, criterion=1.e-10))}
        mixed, short, continued = trace(False,-10.), trace(True,-10.), trace(True,-10.+1.e-13)
        continued[38] = dict(decision=dict(delta=1.e-8, energy_ok=0, norm_ok=1))
        self.assertTrue(shadow_test(mixed,short,continued,37)['false_stop'])
        continued[38]['decision'].update(delta=0., energy_ok=1)
        self.assertFalse(shadow_test(mixed,short,continued,37)['false_stop'])
        with self.assertRaisesRegex(ValueError,'reference'):
            shadow_test(mixed,trace(True,-9.),continued,37)
        short[37]['decision']['norm'] = 0.
        with self.assertRaisesRegex(ValueError,'norm'):
            shadow_test(mixed,short,continued,37)


if __name__ == "__main__":
    unittest.main()
