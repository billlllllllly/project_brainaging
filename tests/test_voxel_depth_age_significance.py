import csv
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import f

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from voxel_depth_age_significance import welch_voxels, corrected_scores, run


def independent_welch(groups):
    n = np.array([len(g) for g in groups])
    means = np.array([np.mean(g) for g in groups])
    variance = np.array([np.var(g, ddof=1) for g in groups])
    weights = n/variance
    k = len(groups)
    center = np.sum(weights*means)/weights.sum()
    correction = np.sum((1-weights/weights.sum())**2/(n-1))
    statistic = np.sum(weights*(means-center)**2)/(k-1)/(1+2*(k-2)*correction/(k*k-1))
    return statistic, f.sf(statistic, k-1, (k*k-1)/(3*correction))


class DepthSignificanceTests(unittest.TestCase):
    def test_individual_values_unequal_variances_zero_exclusion_and_80_plus(self):
        ages = np.array([50, 51, 52, 59, 60, 61, 69, 70, 71, 79, 80, 81, 90, 95])
        values = np.array([[.1, 0], [.2, np.nan], [.4, .2], [.9, .5],
                           [.4, .6], [.8, .7], [1.5, .8], [.6, 1.1], [1.2, 1.3], [2.2, 1.4],
                           [.8, 1.5], [1.3, 1.8], [2.8, 2.1], [3.5, 2.4]])
        actual = welch_voxels(values, ages)
        for voxel in range(2):
            groups = []
            for start in (50, 60, 70, 80):
                g = values[(ages >= start) & ((ages < start+10) if start < 80 else True), voxel]
                groups.append(g[np.isfinite(g) & (g != 0)])
            statistic, p = independent_welch(groups)
            self.assertAlmostEqual(actual['welch_f'][voxel], statistic, places=12)
            self.assertAlmostEqual(actual['p'][voxel], p, places=12)
        np.testing.assert_array_equal(actual['n'][:, 1], [2, 3, 3, 4])
        self.assertGreater(actual['mean'][3, 0], 2)  # No clipping >2.

    def test_missing_and_constant_voxels_are_explicitly_handled(self):
        ages = np.repeat([50, 60, 70, 80], [3, 4, 5, 6])
        values = np.zeros((len(ages), 3))
        values[:, 0] = 0.1
        values[:, 1] = ages/100
        result = welch_voxels(values, ages)
        self.assertEqual(result['p'][0], 1)
        self.assertEqual(result['welch_f'][0], 0)
        self.assertEqual(result['test_status'][0], 'identical_constants')
        self.assertTrue(np.isnan(result['p'][1]))
        self.assertEqual(result['test_status'][1], 'zero_group_variance')
        self.assertTrue(np.isnan(result['p'][2]))
        self.assertEqual(result['test_status'][2], 'insufficient_group_n')

    def test_fdr_is_one_joint_family_and_scores_keep_missing(self):
        q, score = corrected_scores([.001, .05, .06, .9, np.nan])
        np.testing.assert_allclose(q[:4], [.004, .08, .08, .9])
        np.testing.assert_allclose(score[:4], -np.log10(q[:4]))
        self.assertTrue(np.isnan(score[4]))
        self.assertTrue(np.isfinite(corrected_scores([0])[1][0]))
        for p in ([-.1], [1.1], [np.inf]):
            with self.assertRaises(ValueError):
                corrected_scores(p)

    def test_end_to_end_two_regions_export_joint_q_and_original_coordinates(self):
        with tempfile.TemporaryDirectory(dir=PROJECT/'tests') as directory:
            root = Path(directory)
            data = root/'data'
            data.mkdir()
            atlas = np.zeros((5, 5, 5), dtype=np.int16)
            atlas[1:3, 1:3, 1:3] = 1
            atlas[3, 3, 3] = 2
            affine = np.diag([-2., 2., 2., 1.])
            affine[0, 3] = 90
            atlas_path, xml, ages_path = root/'atlas.nii.gz', root/'labels.xml', root/'ages.csv'
            nib.save(nib.Nifti1Image(atlas, affine), atlas_path)
            xml.write_text('<atlas><data><label index="1">One</label><label index="2">Two</label></data></atlas>')
            ages = [50, 59, 60, 69, 70, 79, 80, 90]
            ages_path.write_text('subject_id,label\n'+''.join(f'ACN{i:03},{age}\n' for i, age in enumerate(ages)))
            for i, age in enumerate(ages):
                volume = np.zeros(atlas.shape)
                volume[atlas > 0] = .2 + i*.07 + np.arange(9)*.01
                nib.save(nib.Nifti1Image(volume, affine), data/f'sub-ACN{i:03}.nii.gz')
            output = root/'output'
            result, metadata = run(data, ages_path, atlas_path, xml, output, labels=[1, 2], factor=1, dpi=30)
            self.assertEqual(metadata['subjects'], 8)
            self.assertEqual(metadata['tested_voxels'], 9)
            self.assertEqual(metadata['correction_family_size'], 9)
            q, _ = corrected_scores(result['p'])
            np.testing.assert_allclose(result['q'], q)
            np.testing.assert_array_equal(atlas[tuple(result['coordinates_ijk0'].T)], result['label_ids'])
            np.testing.assert_allclose(result['coordinates_mm'], nib.affines.apply_affine(affine, result['coordinates_ijk0']))
            np.testing.assert_array_equal(result['n'], np.full((4, 9), 2))
            self.assertEqual(sorted(p.name for p in output.rglob("*") if p.is_file()),
                             ["label_01_depth_significance.jpg", "label_02_depth_significance.jpg"])


if __name__ == '__main__':
    unittest.main()
