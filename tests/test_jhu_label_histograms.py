import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jhu_label_histograms import region_counts, run, jhu_age_group_start, jhu_age_group_label
from age_variation import group_summary


class JHULabelHistogramTests(unittest.TestCase):
    def test_80_plus_merges_people_with_equal_weights(self):
        ages = [80, 89.99, 90]
        groups = {}
        for index, age in enumerate(ages):
            groups.setdefault(jhu_age_group_start(age, 80), []).append(index)
        summary = group_summary(np.array([[2, 0], [2, 0], [0, 10]]), groups)
        self.assertEqual(list(summary), [80])
        self.assertEqual(summary[80]["n"], 3)
        np.testing.assert_allclose(summary[80]["mean"], [4/3, 10/3])
        self.assertFalse(np.allclose(summary[80]["mean"], [1, 5]))
        self.assertEqual(jhu_age_group_start(79.99, 80), 70)
        self.assertEqual(jhu_age_group_start(100, 80), 80)
        self.assertEqual(jhu_age_group_label(80, 80), "80+")
        self.assertEqual(jhu_age_group_label(70, 80), "70-79")

    def test_mask_excludes_background_zero_and_nonfinite(self):
        values = np.array([0, 0.049, 0.05, np.nan, np.inf, 99]).reshape(2, 3, 1)
        counts, stats = region_counts(values, np.array([0, 1, 2, 3, 4]), np.array([0, 0.05, 0.1]))
        np.testing.assert_array_equal(counts, [1, 1])
        self.assertEqual(stats["excluded_zero_voxels"], 1)
        self.assertEqual(stats["excluded_nonfinite_voxels"], 2)
        self.assertEqual(stats["valid_voxels"], 2)

    def test_full_range_is_retained_and_out_of_range_is_rejected(self):
        counts, stats = region_counts(np.array([0.1, 2.1]), np.array([0, 1]), np.array([0, 1, 2, 3]))
        np.testing.assert_array_equal(counts, [1, 0, 1])
        self.assertEqual(stats["max"], 2.1)
        with self.assertRaises(ValueError):
            region_counts(np.array([2.1]), np.array([0]), np.array([0, 1, 2]))

    def test_age_average_uses_individual_region_counts_and_checks_affine(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, output = root / "data", root / "output"
            data.mkdir()
            age_csv = root / "age.csv"
            age_csv.write_text("subject_id,label\nACN001,50\nACN002,59\nACN003,60\n")
            atlas_path, xml_path = root / "atlas.nii.gz", root / "labels.xml"
            atlas = np.array([3, 3, 4, 4, 5, 5], dtype=np.int16).reshape(2, 3, 1)
            nib.save(nib.Nifti1Image(atlas, np.eye(4)), atlas_path)
            xml_path.write_text('<atlas><data><label index="3">Genu</label><label index="4">Body</label><label index="5">Splenium</label></data></atlas>')
            volumes = [[0.02, 0.02, 0.07, 0, 2.1, 0],
                       [0.12, 0, 0.17, 0.17, 0, 0],
                       [0.22, 0.22, 0.27, 0, 0.32, 0]]
            for i, values in enumerate(volumes, 1):
                array = np.array(values).reshape(atlas.shape)
                nib.save(nib.Nifti1Image(array, np.eye(4)), data / f"sub-ACN{i:03}.nii.gz")
            summaries, edges = run(data, age_csv, atlas_path, xml_path, output, dpi=30)
            self.assertEqual(summaries[0][50]["n"], 2)
            self.assertEqual(summaries[2][50]["n"], 1)
            means = dict(zip(edges, summaries[0][50]["mean"]))
            self.assertEqual(means[0.0], 1)
            self.assertEqual(means[0.05], 0)
            self.assertEqual(means[0.1], 0.5)
            self.assertEqual([path.name for path in output.iterdir()], ["jhu_labels_age_group_mean_histograms.jpg"])
            age_csv.write_text("subject_id,label\nACN001,80\nACN002,89\nACN003,90\n")
            merged, _ = run(data, age_csv, atlas_path, xml_path, output, dpi=30, age_top_code=80)
            self.assertEqual(list(merged[0]), [80])
            self.assertEqual(merged[0][80]["n"], 3)
            self.assertEqual(merged[2][80]["n"], 2)
            self.assertAlmostEqual(merged[0][80]["mean"][0], 2/3)
            shifted = np.eye(4)
            shifted[0, 3] = 1
            nib.save(nib.Nifti1Image(atlas, shifted), atlas_path)
            with self.assertRaisesRegex(ValueError, "grids differ"):
                run(data, age_csv, atlas_path, xml_path, output, dpi=30)


if __name__ == "__main__":
    unittest.main()
