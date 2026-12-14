#!/usr/bin/env python3
"""Final-energy parsing must also cover Cluster-LNO and multi-step outputs."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_gpu_suites import read_output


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


if __name__ == "__main__":
    unittest.main()
