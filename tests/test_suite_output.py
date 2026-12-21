#!/usr/bin/env python3
"""Final-energy parsing must also cover Cluster-LNO and multi-step outputs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_gpu_suites import read_output
from run_gpu_suites import read_result_rows
from benchmark_adaptive_scf import diagnostics, populations, summarize, LIMIT
from benchmark_scf_v3 import cases
from calibrate_scf_oa import calibrate, keywords, forecast
from summarize_scf_v3 import compare, interval, read_sessions
from run_scf_checkpoint import compare_replay, read_trace, shadow_test


class SuiteOutputTest(unittest.TestCase):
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

    def test_paired_startup_blocks(self):
        rows = [dict(group=i//5,pair=i,label=k,wall_s=t,steps=30,index=j,
                     converged=True,accepted=True)
                for i in range(30) for j,(k,t) in enumerate([('a',100.),('b',90.)])]
        self.assertEqual(interval({1:[-2,-2],2:[3,3]},count=500),[-2,3])
        self.assertIsNone(interval({1:[-3]*30}))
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
