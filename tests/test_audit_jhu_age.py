import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_jhu_age import bh_adjust, selections, subject_summary


class AgeAuditTests(unittest.TestCase):
    def test_fdr_matches_independent_library_and_keeps_input_order(self):
        p = np.array([0.9, 0.003, 0.02, 0.02, 1, 0, 0.4])
        np.testing.assert_allclose(bh_adjust(p), false_discovery_control(p, method="bh"))
        for values in ([np.nan], [-0.1], [1.1]):
            with self.assertRaises(ValueError):
                bh_adjust(values)

    def test_subject_summary_keeps_tail_and_excludes_only_missing_values(self):
        result = subject_summary(np.array([0, 0.1, 0.4, 2.5, np.nan, np.inf]))
        self.assertEqual(result["valid_voxels"], 3)
        self.assertEqual(result["excluded_zero_voxels"], 1)
        self.assertEqual(result["excluded_nonfinite_voxels"], 2)
        self.assertAlmostEqual(result["mean"], 1)
        self.assertEqual(result["median"], 0.4)
        self.assertAlmostEqual(result["fraction_above_2"], 1/3)
        self.assertAlmostEqual(result["mean_at_most_2"], 0.25)
        with self.assertRaises(ValueError):
            subject_summary(np.array([0, np.nan]))

    def test_age_groups_cover_80_and_90_without_overlap(self):
        ages = np.array([49, 50, 59, 60, 69, 70, 79, 80, 90, 101])
        masks = selections(ages)
        np.testing.assert_array_equal(np.stack(masks).sum(axis=0), [0, 1, 1, 1, 1, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(ages[masks[3]], [80, 90, 101])


if __name__ == "__main__":
    unittest.main()
