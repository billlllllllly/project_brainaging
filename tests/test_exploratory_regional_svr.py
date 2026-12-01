"""Verify regional summaries against known individual-subject measurements."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from exploratory_regional_svr import regional_features


class RegionalFeatureTests(unittest.TestCase):
    def test_exclusions_population_sd_and_empty_regions(self):
        labels = np.repeat(np.arange(1, 51), 5)
        values = np.tile([[1., 3., 0., np.nan, np.inf],
                          [4., 0., 0., np.nan, -np.inf],
                          [0., 0., 0., np.nan, np.inf]], (1, 50))
        means, sds, counts = regional_features(values, labels)
        # Retain 3 and 4 (>2), exclude zero/nonfinite, and use ddof=0.
        np.testing.assert_allclose(means[0], 2.)
        np.testing.assert_allclose(sds[0], 1.)
        np.testing.assert_array_equal(counts[0], 2)
        np.testing.assert_allclose(means[1], 4.)
        np.testing.assert_allclose(sds[1], 0.)
        np.testing.assert_array_equal(counts[1], 1)
        self.assertTrue(np.isnan(means[2]).all())
        self.assertTrue(np.isnan(sds[2]).all())
        np.testing.assert_array_equal(counts[2], 0)

    def test_each_region_and_subject_is_summarized_independently(self):
        labels = np.repeat(np.arange(1, 51), 3)
        values = np.vstack([np.arange(1., 151.), np.arange(151., 301.)])
        means, sds, counts = regional_features(values, labels)
        np.testing.assert_allclose(means[0], np.arange(2., 151., 3))
        np.testing.assert_allclose(means[1], np.arange(152., 301., 3))
        np.testing.assert_allclose(sds, np.sqrt(2./3))
        np.testing.assert_array_equal(counts, 3)


if __name__ == "__main__":
    unittest.main()
