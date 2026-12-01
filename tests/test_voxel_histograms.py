"""Scientific count/boundary and NIfTI-to-output integration checks."""

import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voxel_histograms import age_group_start, bin_edges, histogram_values, collect_histograms, run


class HistogramTests(unittest.TestCase):
    def test_half_open_bins_with_negative_values_and_exact_edges(self):
        values = np.array([-0.10, -0.05, -0.001, 0.001, 0.049, 0.05, 0.10, 0.15])
        first, counts = histogram_values(values, 0.05)
        np.testing.assert_array_equal(counts, [1, 2, 2, 1, 1, 1])
        np.testing.assert_allclose(bin_edges(first, first + len(counts), 0.05),
                                   [-0.10, -0.05, 0, 0.05, 0.10, 0.15, 0.20])
        self.assertEqual(counts.sum(), len(values))

    def test_values_immediately_adjacent_to_boundary(self):
        values = np.array([np.nextafter(0.15, -np.inf), 0.15, np.nextafter(0.15, np.inf)])
        first, counts = histogram_values(values, 0.05)
        self.assertEqual(first, 2)
        np.testing.assert_array_equal(counts, [1, 2])
        self.assertEqual(age_group_start(59.999), 50)
        self.assertEqual(age_group_start(60), 60)
        self.assertEqual(age_group_start(100), 100)

    def test_end_to_end_raw_counts_equal_weight_averages_and_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            arrays = {
                "ACN0001": [0, 0.01, 0.02, 0.05, np.nan, np.inf],
                "ACN0002": [0, 0.01, 0.05, 0.06, 0.07, 0.08],
                "ACN0003": [0, -0.01, 0.15, 0, 0, 0],
                "ACN0004": [0, 0.01, 0, 0, 0, 0],
                "ACN0005": [0, 0, 0, 0, 0, 0],
            }
            for subject_id, values in arrays.items():
                img = nib.Nifti1Image(np.array(values, dtype=np.float64).reshape(1, 2, 3), np.eye(4))
                nib.save(img, data / f"wm_sub-{subject_id}.nii.gz")
            (data / "wm_sub-ACN0006.nii.gz").write_bytes(b"invalid NIfTI file")
            ages = root / "ages.csv"
            ages.write_text("subject_id,label\nACN0001,50\nACN0002,59\nACN0003,60\nACN0005,60\nACN0006,70\n", encoding="utf-8")
            out = root / "out"
            result = run(data, ages, out, dpi=60)
            self.assertEqual(result["files_found"], 6)
            self.assertEqual(result["files_failed"], 1)
            self.assertEqual(result["individual_plots_written"], 5)
            self.assertEqual(result["groups"], {"50-59": 2, "60-69": 1})
            self.assertEqual(result["smoothing_sigma_bins"], 0)
            subjects, matrix, edges, groups, *_ = collect_histograms(data, ages, .05)
            summaries = {subject.summary["subject_id"]: subject.summary for subject in subjects}
            self.assertEqual(summaries["ACN0001"]["valid_voxels"], 3)
            self.assertEqual(summaries["ACN0001"]["excluded_nonfinite_voxels"], 2)
            young = matrix[groups[50]].mean(axis=0)
            self.assertEqual(young[np.flatnonzero(edges[:-1] == 0)[0]], 1.5)
            self.assertEqual(young[np.flatnonzero(edges[:-1] == .05)[0]], 2.5)
            self.assertTrue((out / "histograms" / "wm_sub-ACN0001.jpg").is_file())
            self.assertTrue((out / "age_group_mean_histograms.jpg").is_file())
            smoothed = run(data, ages, out, dpi=60, sigma_bins=1.5)
            self.assertEqual(smoothed["individual_plots_written"], 5)
            self.assertEqual(smoothed["smoothing_sigma_bins"], 1.5)
            self.assertEqual({p.suffix for p in out.rglob("*") if p.is_file()}, {".jpg"})


if __name__ == "__main__":
    unittest.main()
