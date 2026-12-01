from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from voxel_significance_3d import color_scale, render_jpeg, run


class Significance3DTests(unittest.TestCase):
    def test_subset_keeps_full_source_color_range_and_saves_only_jpeg(self):
        coords = np.array([[2,-4,28],[0,-2,30],[-2,0,32],[-4,2,34],[-6,4,36.]])
        regions = [dict(label_id=4, name_zh="Body"), dict(label_id=6, name_zh="Fornix")]
        q = np.array([1., .05, 10**-25.2, np.nan, .01])
        scores = -np.log10(q)
        with tempfile.TemporaryDirectory(dir=PROJECT / "tests") as directory:
            output = Path(directory)
            inputs = (SimpleNamespace(affine=np.eye(4)), regions, np.array([4,4,6,6,6]),
                      coords, [{"age_years": 60}], np.empty((1,5)))
            with patch("voxel_significance_3d.read_subjects", return_value=inputs), \
                    patch("voxel_significance_3d.welch_by_label", return_value={"q": q, "score": scores}), \
                    patch("voxel_significance_3d.render_jpeg", wraps=render_jpeg) as render:
                run(None, None, None, None, output, labels=[4], family_labels=[4,6], dpi=35)
            self.assertEqual(render.call_args.args[-2].vmax, 26)
            np.testing.assert_array_equal(render.call_args.args[3], coords[:2])
            with Image.open(output / "plots" / "label_04_significance_3d.jpg") as image:
                self.assertEqual(image.format, "JPEG")
                image.verify()
            self.assertEqual([p.name for p in output.rglob("*") if p.is_file()],
                             ["label_04_significance_3d.jpg"])

    def test_empty_significance_family_has_a_finite_color_scale(self):
        self.assertEqual(color_scale(np.array([np.nan])).vmax, 1)


if __name__ == "__main__":
    unittest.main()
