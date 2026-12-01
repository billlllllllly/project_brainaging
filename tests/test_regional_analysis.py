import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from regional_analysis import aggregate_regions, make_blocks, summarize_volume
from age_variation import group_summary


class RegionalAnalysisTests(unittest.TestCase):
    def test_cube_partition_equals_whole_volume_including_partial_edges(self):
        array = np.arange(60, dtype=float).reshape(5, 4, 3) / 100
        array[0, 0, 1] = np.nan
        array[0, 0, 2] = np.inf
        array[0, 1, 0] = -0.05
        affine = np.diag([-2.0, 2.0, 2.0, 1.0])
        blocks, grid, voxels = make_blocks(array.shape, affine, cube_mm=4)
        self.assertEqual(grid, (3, 2, 2))
        np.testing.assert_array_equal(voxels, [2, 2, 2])
        self.assertTrue(any(b["boundary_partial"] for b in blocks))
        edges = np.arange(-2, 21) * 0.05
        hist, totals, means, stats = summarize_volume(array, blocks, edges)
        valid = array[np.isfinite(array) & (array != 0)]
        expected, _ = np.histogram(valid, edges)
        np.testing.assert_array_equal(hist.sum(axis=0), expected)
        self.assertEqual(totals.sum(), valid.size)
        self.assertEqual(sum(row["total_voxels"] for row in stats), array.size)
        np.testing.assert_allclose(np.nansum(means * totals) / totals.sum(), valid.mean())

    def test_equal_subject_weights_and_empty_regions_excluded(self):
        hist = np.array([[[1, 1], [0, 0]], [[2, 0], [0, 0]], [[0, 0], [2, 2]]], dtype=np.uint32)
        totals = hist.sum(axis=2)
        means = np.array([[0.5, np.nan], [0.2, np.nan], [np.nan, 0.7]])
        result = aggregate_regions(hist, totals, means, [0, 1, 2])
        np.testing.assert_array_equal(result["n"], [2, 1])
        np.testing.assert_allclose(result["histogram"], [[1.5, 0.5], [2, 2]])
        np.testing.assert_allclose(result["proportion"], [[0.75, 0.25], [0.5, 0.5]])
        np.testing.assert_allclose(result["mean"], [0.35, 0.7])

    def test_proportions_average_after_individual_normalization(self):
        hist = np.array([[[1, 1]], [[9, 1]]], dtype=np.uint32)
        result = aggregate_regions(hist, hist.sum(axis=2), np.array([[0.5], [0.5]]), [0, 1])
        np.testing.assert_allclose(result["proportion"], [[0.7, 0.3]])
        np.testing.assert_allclose(result["histogram"], [[5, 1]])

    def test_sample_standard_deviation_is_between_subjects(self):
        summaries = group_summary(np.array([[1, 2], [3, 6], [7, 8]]), {50: [0, 1], 60: [2]})
        np.testing.assert_allclose(summaries[50]["mean"], [2, 4])
        np.testing.assert_allclose(summaries[50]["sd"], [np.sqrt(2), np.sqrt(8)])
        self.assertTrue(np.isnan(summaries[60]["sd"]).all())


if __name__ == "__main__":
    unittest.main()
