import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
from PIL import Image
import numpy as np
from scipy.optimize import minimize

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from voxel_depth import calculate_depth, zero_surface, surface_distances, closest_points_on_triangles, plot_depth


class VoxelDepthTests(unittest.TestCase):
    def test_point_to_triangle_uses_face_interior_edges_and_vertices(self):
        triangle = np.array([[[0., 0, 0], [2, 0, 0], [0, 2, 0]]])
        for point, expected in [([0.5, 0.5, 3], [0.5, 0.5, 0]),
                                ([2, 2, 1], [1, 1, 0]), ([-1, -1, 0], [0, 0, 0])]:
            np.testing.assert_allclose(closest_points_on_triangles(point, triangle)[0], expected, atol=1e-12)
        with self.assertRaises(ValueError):
            closest_points_on_triangles([0, 0, 0], np.zeros((1, 3, 3)))

    def test_triangle_projection_matches_independent_constrained_optimizer(self):
        rng = np.random.default_rng(421)
        for _ in range(12):
            triangle, point = rng.normal(size=(3, 3)), rng.normal(size=3)
            a, b, c = triangle
            objective = lambda uv: np.sum((a+uv[0]*(b-a)+uv[1]*(c-a)-point)**2)
            optimum = minimize(objective, [1/3, 1/3], bounds=[(0, 1), (0, 1)],
                               constraints=[dict(type="ineq", fun=lambda uv: 1-uv.sum())],
                               method="SLSQP", options=dict(ftol=1e-12, maxiter=200))
            self.assertTrue(optimum.success)
            closest = closest_points_on_triangles(point, triangle[None])[0]
            self.assertAlmostEqual(np.sum((closest-point)**2), optimum.fun, places=8)

    def test_accelerated_mesh_search_matches_exhaustive_reference(self):
        rng = np.random.default_rng(82)
        vertices = rng.normal(size=(120, 3))*3
        faces = np.arange(120).reshape(-1, 3)
        points = rng.normal(size=(20, 3))*4
        fast, nearest = surface_distances(points, vertices, faces)
        slow, _ = surface_distances(points, vertices, faces, accelerated=False)
        np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(points-nearest, axis=1), fast, atol=1e-12)

    def test_zero_surface_is_exact_for_plane_with_world_orientation(self):
        field = np.indices((5, 5, 5))[0].astype(float)-1.5
        affine = np.diag([-2., 3., 4., 1.])
        affine[:3, 3] = [90, -126, -72]
        vertices, faces = zero_surface(field, affine)
        np.testing.assert_allclose(vertices[:, 0], 87)
        ijk = np.array([[0, 2, 2], [1.5, 2, 2], [2.5, 2, 2]])
        points = nib.affines.apply_affine(affine, ijk)
        depth, _ = surface_distances(points, vertices, faces)
        np.testing.assert_allclose(depth, [3, 0, 2], atol=1e-12)

    def test_depth_pipeline_slab_has_surface_between_centers_and_no_image_cap(self):
        mask = np.zeros((5, 5, 5), dtype=bool)
        mask[:3] = True
        result = calculate_depth(mask, np.diag([2., 3., 4., 1.]), factor=4)
        # Known face is between i=2 and i=3, at x=5 mm. Image's i=0 face
        # is unknown and must NOT create an artificial nearby boundary.
        for coordinate, expected in [([0, 2, 2], 5), ([1, 2, 2], 3), ([2, 2, 2], 1)]:
            index = np.flatnonzero(np.all(result['coordinates_ijk0'] == coordinate, axis=1))[0]
            self.assertAlmostEqual(result['depth_mm'][index], expected, places=10)
        self.assertTrue(result['metadata']['region_touches_image_boundary'])
        self.assertTrue(np.isnan(result['depth_map'][~mask]).all())
        np.testing.assert_allclose(result['metadata']['dense_spacing_mm'], [0.5, 0.75, 1])

    def test_pipeline_exports_and_preserves_mm_under_rigid_transform(self):
        mask = np.zeros((7, 7, 7), dtype=bool)
        mask[2:5, 2:5, 2:5] = True
        affine = np.diag([2., 2., 2., 1.])
        result = calculate_depth(mask, affine, factor=2)
        rotated = np.array([[0., -2, 0, 30], [-2, 0, 0, -50], [0, 0, 2, 12], [0, 0, 0, 1]])
        transformed = calculate_depth(mask, rotated, factor=2)
        np.testing.assert_allclose(result['depth_mm'], transformed['depth_mm'], atol=1e-10)
        np.testing.assert_array_equal(result['coordinates_ijk0'], transformed['coordinates_ijk0'])
        self.assertTrue(np.all(result['depth_mm'] > 0))
        with tempfile.TemporaryDirectory(dir=PROJECT/'tests') as directory:
            output = Path(directory)
            plot = output / "label_6_depth.jpg"
            plot_depth(plot, result, 6)
            with Image.open(plot) as image:
                self.assertEqual(image.format, "JPEG")
                image.verify()
            self.assertEqual(list(output.iterdir()), [plot])

    def test_invalid_masks_affines_and_factors_are_rejected(self):
        for mask in (np.zeros((3, 3, 3)), np.ones((3, 3, 3)), np.full((3, 3, 3), 6), np.zeros((3, 3))):
            with self.assertRaises(ValueError):
                calculate_depth(mask, np.eye(4))
        mask = np.zeros((3, 3, 3), dtype=bool)
        mask[1, 1, 1] = True
        affine = np.eye(4)
        affine[0, 1] = 0.2
        with self.assertRaisesRegex(ValueError, 'sheared'):
            calculate_depth(mask, affine)
        with self.assertRaises(ValueError):
            calculate_depth(mask, np.eye(4), 0)


if __name__ == '__main__':
    unittest.main()
