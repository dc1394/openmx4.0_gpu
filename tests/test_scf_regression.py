import unittest
from run_scf_regression import computational_time, summarize
from run_scf_water import check_initial_hartree, compare


class RegressionTests(unittest.TestCase):
    def test_slowest_rank(self):
        line = "   Total Computational Time =     3        1.120          0        2.310\n"
        self.assertEqual(computational_time(line), 2.31)
        for bad in ("", line * 2, line.replace("2.310", "nan"), line.replace("2.310", "0")):
            with self.assertRaises(ValueError):
                computational_time(bad)

    def test_noise_and_slowdown(self):
        def runs(*times):
            return [dict(application_seconds=t, wall_seconds=t + 1) for t in times]
        samples = dict(baseline=runs(10, 11, 10), candidate=runs(11, 12, 90))
        self.assertTrue(summarize(samples, 1.3)["passed"])
        self.assertFalse(summarize(samples, 1.1)["passed"])
        samples["candidate"].pop()
        with self.assertRaises(ValueError):
            summarize(samples, 1.3)

    def test_accuracy(self):
        expected = ([1., 2.], [0.] * 9)
        for result in (([1., 2.00000011], expected[1]), (expected[0], [0.] * 8 + [1.1e-6]),
                       (expected[0], [0.] * 8 + [float("nan")]), (expected[0], [0.] * 8)):
            with self.assertRaises(ValueError):
                compare(result, expected)

    def test_initial_hartree(self):
        reference = "  UH0.  -20.135991826795\n  UH0.  -19.813198680451\n"
        self.assertEqual(check_initial_hartree("  UH0   = -20.135991826795\n", reference), 0.0)
        for output in ("", "UH0 = nan", "UH0 = -20.135991784158"):
            with self.assertRaises(ValueError):
                check_initial_hartree(output, reference)


if __name__ == "__main__":
    unittest.main()
