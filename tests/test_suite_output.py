#!/usr/bin/env python3
"""Final-energy parsing must also cover Cluster-LNO and multi-step outputs."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_gpu_suites import read_output
from run_gpu_suites import read_result_rows
from benchmark_adaptive_scf import diagnostics, populations, summarize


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


if __name__ == "__main__":
    unittest.main()
