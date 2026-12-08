"""Check polynomial OLS against explicit monomials and held-out transforms."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from label_pca_polynomial import make_model


class PolynomialTests(unittest.TestCase):
    def test_known_quadratic_and_cubic_with_interactions(self):
        rng = np.random.default_rng(72)
        train = rng.normal(size=(100, 2))
        evaluation = rng.normal(size=(20, 2))
        for degree in (2, 3):
            def target(x):
                a, b = x.T
                y = 50 + 2*a - b + 3*a*a + 4*a*b - b*b
                return y if degree == 2 else y + 2*a*a*b - 3*b**3
            model = make_model(degree).fit(train, target(train))
            np.testing.assert_allclose(model.predict(evaluation), target(evaluation), atol=1e-10)
            self.assertEqual(model[1].n_output_features_, 5 if degree == 2 else 9)
            before = model[0].mean_.copy(), model[0].var_.copy(), model[-1].coef_.copy()
            model.predict(evaluation*1000)
            for actual, expected in zip((model[0].mean_, model[0].var_, model[-1].coef_), before):
                np.testing.assert_array_equal(actual, expected)

    def test_underdetermined_matches_explicit_minimum_norm_solution(self):
        rng = np.random.default_rng(28)
        x, y = rng.normal(size=(8, 4)), rng.normal(size=8)
        model = make_model(3).fit(x, y)
        features = model[:-1].transform(x)
        centered = features-features.mean(0)
        expected = np.linalg.lstsq(centered, y-y.mean(), rcond=max(centered.shape)*np.finfo(float).eps)[0]
        np.testing.assert_allclose(model[-1].coef_, expected, atol=1e-10)
        np.testing.assert_allclose(model.predict(x), y, atol=1e-10)
        with self.assertRaises(ValueError):
            make_model(4)


if __name__ == "__main__":
    unittest.main()
