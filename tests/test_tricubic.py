from PIL import Image
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.interpolate import CubicHermiteSpline

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from tricubic import tricubic_interpolate, tricubic_world, resample_tricubic


class TricubicTests(unittest.TestCase):
    def test_original_knots_are_preserved_even_next_to_nan(self):
        volume = np.random.default_rng(12).normal(size=(5, 6, 4))
        volume[2, 2, 2] = np.nan
        coordinates = np.indices(volume.shape).reshape(3, -1).T
        actual = tricubic_interpolate(volume, coordinates, chunk_size=7)
        np.testing.assert_allclose(actual, volume.ravel(), rtol=0, atol=0, equal_nan=True)
        self.assertEqual(tricubic_interpolate(volume, np.empty((0, 3))).shape, (0,))

    def test_interior_reproduces_known_quadratic_tensor_field(self):
        def field(i, j, k):
            return 3 + 2*i - j + 0.4*k + i*i + 0.2*j*k + 0.03*i*i*j*k*k
        volume = field(*np.indices((8, 9, 7)))
        points = np.array([[[1.25, 2.7, 3.3], [4.6, 5.2, 2.1]],
                           [[2.5, 3.5, 1.5], [3.13, 1.12, 4.8]]])
        np.testing.assert_allclose(tricubic_interpolate(volume, points), field(*np.moveaxis(points, -1, 0)), atol=1e-12)

    def test_matches_independent_tensor_hermite_spline(self):
        volume = np.random.default_rng(33).normal(size=(4, 4, 4))
        # Independent library evaluates the middle cell from endpoint values
        # and central-difference tangents, successively along each axis.
        def interpolate_axis(array, t):
            slopes = np.stack(((array[2]-array[0])/2, (array[3]-array[1])/2))
            return CubicHermiteSpline([0., 1.], array[1:3], slopes, axis=0)(t)
        for t in np.random.default_rng(44).uniform(0.05, 0.95, size=(10, 3)):
            expected = interpolate_axis(interpolate_axis(interpolate_axis(volume, t[0]), t[1]), t[2])
            np.testing.assert_allclose(tricubic_interpolate(volume, 1+t), expected, atol=1e-12)

    def test_invalid_support_zero_and_overshoot_are_explicit(self):
        volume = np.zeros((4, 4, 4))
        self.assertEqual(tricubic_interpolate(volume, [1.5, 1.5, 1.5]), 0)
        mask = np.ones(volume.shape, dtype=bool)
        mask[0, 0, 0] = False
        self.assertTrue(np.isnan(tricubic_interpolate(volume, [1.5, 1.5, 1.5], valid_mask=mask)))
        self.assertEqual(tricubic_interpolate(volume, [1, 1, 1], valid_mask=mask), 0)
        volume[0, 0, 0] = np.inf
        self.assertTrue(np.isnan(tricubic_interpolate(volume, [1.5, 1.5, 1.5])))
        self.assertEqual(tricubic_interpolate(volume, [1, 1, 1]), 0)
        # Cubic interpolation of a step is allowed to undershoot; no hidden clip.
        step = np.array([0., 0., 0., 1.])[:, None, None]
        self.assertLess(tricubic_interpolate(step, [1.5, 0, 0]), 0)

    def test_bounds_and_rejected_inputs(self):
        volume = np.arange(64.).reshape(4, 4, 4)
        points = [[-100, 1, 2], [1, 1, 2], [3.1, 1, 2]]
        result = tricubic_interpolate(volume, points)
        self.assertTrue(np.isnan(result[[0, 2]]).all())
        self.assertEqual(result[1], volume[1, 1, 2])
        np.testing.assert_allclose(tricubic_interpolate(volume, points, bounds="nearest"), volume[[0, 1, 3], 1, 2])
        with self.assertRaises(ValueError):
            tricubic_interpolate(volume, points, bounds="raise")
        for bad in (np.zeros((2, 2)), np.empty((0, 2, 2)), np.ones((2, 2, 2), dtype=complex)):
            with self.assertRaises(ValueError):
                tricubic_interpolate(bad, [0, 0, 0])
        for kwargs in ({"chunk_size": 0}, {"chunk_size": 1.5}, {"bounds": "wrap"}, {"valid_mask": np.zeros((2, 2, 2))}):
            with self.assertRaises(ValueError):
                tricubic_interpolate(volume, [1, 1, 1], **kwargs)
        for point in ([1, 2], [np.nan, 1, 1], [np.inf, 1, 1]):
            with self.assertRaises(ValueError):
                tricubic_interpolate(volume, point)
        for factor in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                resample_tricubic(volume, np.eye(4), factor)

    def test_world_coordinates_and_resampled_affine_preserve_source_centers(self):
        volume = np.random.default_rng(9).normal(size=(4, 5, 3))
        # Negative orientation, anisotropy and shear must all be honored.
        affine = np.array([[-2., 0.3, 0, 90], [0, 3, 0, -126], [0, 0, 4, -72], [0, 0, 0, 1]])
        points = np.array([[1.2, 2.3, 1.4], [2., 3., 1.]])
        world = nib.affines.apply_affine(affine, points)
        np.testing.assert_allclose(tricubic_world(volume, world, affine), tricubic_interpolate(volume, points), atol=1e-12)
        dense, target_affine = resample_tricubic(volume, affine, factor=2, chunk_size=29)
        self.assertEqual(dense.shape, (7, 9, 5))
        np.testing.assert_array_equal(dense[::2, ::2, ::2], volume)
        np.testing.assert_allclose(nib.affines.apply_affine(target_affine, np.array(dense.shape)-1),
                                   nib.affines.apply_affine(affine, np.array(volume.shape)-1))
        np.testing.assert_array_equal(target_affine[:3, 3], affine[:3, 3])
        self.assertEqual(resample_tricubic(np.ones((1, 1, 1)), affine, 3)[0].shape, (1, 1, 1))
        with self.assertRaises(ValueError):
            tricubic_world(volume, [0, 0, 0], np.zeros((4, 4)))

    def test_cli_saves_only_a_jpeg(self):
        with tempfile.TemporaryDirectory(dir=PROJECT / "tests") as directory:
            root = Path(directory)
            source, target = root / "input.nii.gz", root / "dense.jpg"
            volume = np.arange(27, dtype=np.int16).reshape(3, 3, 3)
            affine = np.diag([-2., 2., 2., 1.])
            affine[0, 3] = 90
            nib.save(nib.Nifti1Image(volume, affine), source)
            subprocess.run([sys.executable, str(PROJECT / "src" / "tricubic.py"),
                            "--input", str(source), "--output", str(target), "--factor", "2"],
                           check=True, capture_output=True, text=True)
            with Image.open(target) as image:
                self.assertEqual(image.format, "JPEG")
                image.verify()
            self.assertEqual(set(root.iterdir()), {source, target})
            np.testing.assert_array_equal(nib.load(source).get_fdata(), volume)


if __name__ == "__main__":
    unittest.main()
