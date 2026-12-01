from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from voxel_normality import probability_grid, group_diagnostics, simulate_reference, calibrate, correct_family


class VoxelNormalityTests(unittest.TestCase):
    def test_grid_avoids_infinite_endpoints(self):
        p = probability_grid()
        self.assertEqual(len(p), 100)
        self.assertAlmostEqual(p[0], .005)
        self.assertAlmostEqual(p[-1], .995)
        self.assertTrue(np.isfinite(stats.norm.ppf(p)).all())
        with self.assertRaises(ValueError):
            probability_grid(1)

    def test_missing_constants_and_too_few_are_not_normal(self):
        y = np.array([[.1, .1, 0, 1], [.2, .1, np.nan, 2], [.7, .1, np.inf, 0],
                      [0, .1, 0, 0], [np.inf, .1, 0, 0]])
        r = group_diagnostics(y, probability_grid())
        np.testing.assert_array_equal(r["n"], [3, 5, 0, 2])
        np.testing.assert_array_equal(r["status"], ["ok", "constant", "insufficient_n", "insufficient_n"])
        self.assertTrue(np.isnan(r["shapiro_p"][1:]).all())
        self.assertTrue(np.isnan(r["qq_rmse"][1:]).all())

    def test_qq_and_shapiro_match_independent_single_column(self):
        rng = np.random.default_rng(8)
        y = rng.lognormal(size=(64, 6))
        y[:3, 1] = 0
        y[0, 2] = np.nan
        p = probability_grid()
        r = group_diagnostics(y, p)
        for i in range(y.shape[1]):
            observed = y[:, i]
            observed = observed[np.isfinite(observed) & (observed != 0)]
            z = (observed-observed.mean())/observed.std(ddof=1)
            q = np.quantile(z, p, method="linear")
            np.testing.assert_allclose(r["qq_z"][i], q, atol=1e-13)
            self.assertAlmostEqual(r["qq_rmse"][i], np.sqrt(np.mean((q-stats.norm.ppf(p))**2)), places=13)
            test = stats.shapiro(observed)
            self.assertAlmostEqual(r["shapiro_w"][i], test.statistic, places=13)
            self.assertAlmostEqual(r["shapiro_p"][i], test.pvalue, places=13)
        # Shape diagnostics must not confuse a mean/scale change with non-normality.
        transformed = group_diagnostics(10+3*y, p)
        for i in (0, 3, 4, 5):
            np.testing.assert_allclose(transformed["qq_rmse"][i], r["qq_rmse"][i], atol=1e-13)

    def test_joint_bh_is_one_family_across_all_groups(self):
        results = [dict(shapiro_p=np.array([.001, .03, np.nan])), dict(shapiro_p=np.array([.06, .4, .8]))]
        count = correct_family(results)
        self.assertEqual(count, 5)
        expected = stats.false_discovery_control([.001, .03, .06, .4, .8], method="bh")
        actual = np.concatenate([r["shapiro_q"][np.isfinite(r["shapiro_q"])] for r in results])
        np.testing.assert_allclose(actual, expected)
        self.assertTrue(np.isnan(results[0]["shapiro_q"][2]))

    def test_gaussian_reference_reproducible_and_finite(self):
        probabilities = probability_grid()
        a = simulate_reference(43, probabilities, simulations=2000, seed=17)
        b = simulate_reference(43, probabilities, simulations=2000, seed=17)
        np.testing.assert_array_equal(a["sorted_rmse"], b["sorted_rmse"])
        self.assertLess(a["rmse_low025"], a["rmse_median"])
        self.assertLess(a["rmse_median"], a["rmse_upper95"])
        self.assertLess(a["rmse_upper95"], a["rmse_upper975"])
        self.assertTrue(np.all(a["qq_pointwise_high975"] >= a["qq_pointwise_low025"]))

    def test_calibrated_rmse_normal_coverage_and_skew_detection(self):
        probabilities = probability_grid()
        ref = simulate_reference(43, probabilities, simulations=3000, seed=91)
        rng = np.random.default_rng(102)
        y = rng.normal(5, 1, (43, 500))
        r = calibrate(group_diagnostics(y, probabilities), {43: ref})
        fraction = np.mean(r["rmse_over_null95"] > 1)
        self.assertGreater(fraction, .01)
        self.assertLess(fraction, .10)
        skewed = calibrate(group_diagnostics(rng.lognormal(0, 2, (43, 100)), probabilities), {43: ref})
        self.assertGreater(np.mean(skewed["rmse_over_null95"] > 1), .9)
        self.assertTrue(np.all((r["rmse_null_percentile"] >= 0) & (r["rmse_null_percentile"] <= 100)))

if __name__ == "__main__":
    unittest.main()
