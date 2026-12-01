import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voxel_label_analysis import analyze_values, run


class VoxelLabelAnalysisTests(unittest.TestCase):
    def test_each_voxel_has_independent_group_counts_and_statistics(self):
        values = np.array([[1, 0, 0], [3, np.nan, 0], [0, np.inf, 0],
                           [0.2, 0, 0], [0.4, 2.1, 0], [1.6, 2.3, 0]])
        ages = np.array([50, 59, 60, 80, 89, 90])
        groups = analyze_values(values, ages)
        np.testing.assert_array_equal(groups[0]["n"], [2, 0, 0])
        self.assertEqual(groups[0]["mean"][0], 2)
        self.assertAlmostEqual(groups[0]["sample_sd"][0], np.sqrt(2))
        self.assertEqual(groups[3]["cohort_n"], 3)
        np.testing.assert_array_equal(groups[3]["n"], [3, 2, 0])
        self.assertAlmostEqual(groups[3]["mean"][0], 2.2/3)
        self.assertAlmostEqual(groups[3]["mean"][1], 2.2)
        self.assertTrue(np.isnan(groups[3]["mean"][2]))
        self.assertTrue(np.isnan(groups[1]["sample_sd"][0]))

    def test_saves_only_the_heatmap(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            affine = np.diag([-2., 2., 2., 1.])
            affine[0, 3] = 90
            atlas = np.zeros((2, 2, 2), dtype=np.int16)
            atlas[:, 0, 0] = 11
            atlas_path, xml = root / "atlas.nii.gz", root / "labels.xml"
            nib.save(nib.Nifti1Image(atlas, affine), atlas_path)
            xml.write_text('<atlas><data><label index="11">Inferior cerebellar peduncle R</label></data></atlas>')
            age_csv = root / "age.csv"
            age_csv.write_text("subject_id,label\nACN001,50\nACN002,80\nACN003,90\n")
            for i, pair in enumerate([[0.2, 0], [0.4, 2.1], [0.6, 2.3]], 1):
                volume = np.zeros((2, 2, 2))
                volume[:, 0, 0] = pair
                nib.save(nib.Nifti1Image(volume, affine), data / f"sub-ACN{i:03}.nii.gz")
            out = root / "output"
            report = run(11, data, age_csv, atlas_path, xml, out, dpi=30)
            self.assertEqual(report["atlas_voxels"], 2)
            self.assertEqual(report["cohort_n"], {"50-59": 1, "60-69": 0, "70-79": 0, "80+": 2})
            self.assertEqual([path.name for path in out.iterdir()], ["voxel_age_heatmap.jpg"])
            shifted = affine.copy()
            shifted[0, 3] += 1
            nib.save(nib.Nifti1Image(atlas, shifted), atlas_path)
            with self.assertRaisesRegex(ValueError, "grids differ"):
                run(11, data, age_csv, atlas_path, xml, out, dpi=30)


if __name__ == "__main__":
    unittest.main()
