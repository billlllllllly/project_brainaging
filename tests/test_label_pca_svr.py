"""Training-only regional PCA against independent numerical expectations."""
from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from label_pca_svr import fit_training_pca, transform_pca


class LabelPcaTests(unittest.TestCase):
    def test_training_mask_imputation_and_evaluation_transform(self):
        train = np.array([[1., 2., 0., 7.], [2., 0., np.nan, 7.],
                          [3., 6., 0., 7.], [4., 8., np.nan, 7.]])
        pca = fit_training_pca(train)
        np.testing.assert_array_equal(pca["feature_keep"], [True, True, False, False])
        np.testing.assert_allclose(pca["feature_mean"][:2], [2.5, 16/3])
        before = {key: value.copy() for key, value in pca.items() if isinstance(value, np.ndarray)}
        evaluation = np.array([[100., 0., 99., 200.], [np.inf, 3., 10., 5.]])
        actual = transform_pca(evaluation, pca)
        filled = np.array([[100., 16/3], [2.5, 3.]])
        expected = ((filled-pca["feature_mean"][:2])/pca["feature_sd"][:2]-pca["standardized_center"]) @ pca["weights"].T
        np.testing.assert_allclose(actual, expected)
        transform_pca(evaluation*1000, pca)
        for key, value in before.items():
            np.testing.assert_array_equal(value, pca[key])

    def test_threshold_and_basis_match_sklearn_oracle(self):
        rng = np.random.default_rng(92)
        train = 3+rng.normal(size=(50, 12))*.2
        fitted = fit_training_pca(train)
        standardized = (train-train.mean(0))/train.std(0, ddof=1)
        oracle = PCA(n_components=.5, svd_solver="full").fit(standardized)
        k = fitted["retained_components"]
        self.assertEqual(k, oracle.n_components_)
        self.assertGreaterEqual(fitted["cumulative_variance_ratio"][k-1], .5)
        self.assertLess(fitted["cumulative_variance_ratio"][k-2], .5)
        full_oracle = PCA(svd_solver="full").fit(standardized)
        np.testing.assert_allclose(fitted["explained_variance_ratio"], full_oracle.explained_variance_ratio_, atol=1e-12)
        np.testing.assert_allclose(fitted["weights"].T@fitted["weights"], oracle.components_.T@oracle.components_, atol=1e-12)

    def test_one_voxel_and_no_usable_training_features(self):
        fitted = fit_training_pca(np.array([[1.], [2.], [3.], [4.]]))
        self.assertEqual(fitted["retained_components"], 1)
        self.assertAlmostEqual(fitted["explained_variance_ratio"][0], 1.)
        with self.assertRaises(ValueError):
            fit_training_pca(np.array([[0., 5.], [np.nan, 5.], [0., 5.]]))


if __name__ == "__main__":
    unittest.main()
