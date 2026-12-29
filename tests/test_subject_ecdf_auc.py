"""Independent ECDF area oracle and subject-level report tests."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from coupling_dashboard.voxel_ecdf import summarize_subject_auc, summarize_voxel_ecdf
from coupling_dashboard.auc_report import export_auc_report


class SubjectAucTests(unittest.TestCase):
    def test_exact_step_integral_and_equal_subject_weight(self):
        values = np.array([[0, 1, 1, 4], [1, 2, 3, 4], [2, 2, 2, 2],
                           [0, 0, 1, 1], [4, 4, 4, 4]], dtype=float)
        ages = [50, 59.9, 60, 70, 80]
        lo, hi = -.5, 4.5
        result = summarize_subject_auc(values, ages, (lo, hi))
        # Independent exact step integration over all jumps, including ties.
        expected = []
        for row in values:
            jumps = np.unique(np.r_[lo, row[(row > lo) & (row < hi)], hi])
            expected.append(sum((b-a)*np.mean(row <= a) for a,b in zip(jumps[:-1],jumps[1:])))
        np.testing.assert_allclose(result['raw_auc'], expected)
        np.testing.assert_allclose(result['normalized_auc'], np.array(expected)/(hi-lo))
        self.assertEqual([g['n'] for g in result['groups']], [2,1,1,1])
        self.assertAlmostEqual(result['groups'][0]['mean'], np.mean(expected[:2])/(hi-lo))
        self.assertGreater(result['groups'][0]['sd'], 0)
        self.assertIsNone(result['groups'][1]['sd'])
        self.assertEqual(len(result['groups'][0]['values']), 2)
        # Bounds match the actual plotted ECDF, also for explicit clipped thresholds.
        curves = summarize_voxel_ecdf(values, ages, [1,2,3])
        self.assertEqual(curves['subject_auc']['bounds'], [1.,3.])
        np.testing.assert_allclose(curves['subject_auc']['raw_auc'],
                                   np.mean(3-np.clip(values,1,3),axis=1))

    def test_constant_empty_groups_and_invalid_bounds(self):
        result = summarize_subject_auc([[.2,.2],[.2,.2]], [55,56])
        np.testing.assert_allclose(result['normalized_auc'], [.5,.5])
        self.assertIsNone(result['groups'][1]['mean'])
        with self.assertRaises(ValueError):
            summarize_subject_auc([[1,2]], [55], (1,1))

    def test_report_has_subject_rows_group_rows_and_real_images(self):
        ages = [50,59,60,70,80]
        overview = dict(subjects=[dict(id=f'S{i}',age=a) for i,a in enumerate(ages)],
                        tracts=[dict(label=1,name='First'),dict(label=2,name='Second')])
        values = np.arange(20,dtype=float).reshape(5,4)+1
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'report'
            export_auc_report(output,overview,values,np.array([1,1,2,2]))
            report = (output/'subject_auc_report.md').read_text(encoding='utf-8')
            images = sorted((output/'figures').glob('*.png'))
            self.assertEqual(len(images),8)
            for path in images:
                self.assertIn(f'(figures/{path.name})',report)
                self.assertEqual(path.read_bytes()[:8],b'\x89PNG\r\n\x1a\n')
            for file, expected in [('subject_auc.csv',10),('age_group_auc.csv',8)]:
                with (output/file).open(encoding='utf-8-sig') as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))),expected)
            with self.assertRaises(ValueError):
                export_auc_report(output,overview,values,np.array([1,1,2,2]))


if __name__ == '__main__':
    unittest.main()
