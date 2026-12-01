import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from voxel_spatial_blocks import partition_blocks, block_summaries


class SpatialBlockTests(unittest.TestCase):
    def test_eight_corners_and_midpoint_boundary_in_world_mm(self):
        corners = np.array(list(itertools.product([-8., 4.], [-20., 40.], [2., 10.])))
        ids, bounds = partition_blocks(np.vstack([corners, [-2., 10., 6.]]))
        np.testing.assert_array_equal(ids[:8], [1,5,3,7,2,6,4,8])
        self.assertEqual(ids[8], 8)  # Exact midpoint assigned to high half.
        self.assertEqual(bounds['midpoint_mm'], [-2., 10., 6.])

    def test_world_x_flip_does_not_follow_storage_axis(self):
        # The MRI storage x axis is flipped; lower world x must remain low.
        world = np.array([[90., 0., 0.], [88., 0., 0.], [86., 0., 0.]])
        ids, _ = partition_blocks(world)
        np.testing.assert_array_equal(ids, [2,2,1])

    def test_degenerate_axes_empty_blocks_and_tested_denominator(self):
        ids, _ = partition_blocks([[1.,2.,3.]]*4)
        np.testing.assert_array_equal(ids, [1]*4)
        rows = block_summaries(4, ids, np.array([3.,2.,.5,np.nan]), np.array([.001,.01,.3,np.nan]))
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0]['atlas_voxels'], 4)
        self.assertEqual(rows[0]['untestable_voxels'], 1)
        self.assertEqual(rows[0]['significant_fraction'], 2/3)
        self.assertEqual(rows[0]['median_score'], 2)
        self.assertEqual(rows[1]['atlas_voxels'], 0)
        self.assertIsNone(rows[1]['significant_fraction'])
        self.assertIsNone(rows[1]['median_score'])


if __name__ == '__main__':
    unittest.main()
