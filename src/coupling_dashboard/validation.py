"""Fail closed on mixed, stale, reordered, corrupt, or incomplete results."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .associations import associations, bh
from .group_statistics import build_report


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_results(root):
    root = Path(root)
    manifest = json.loads((root/'validation_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1 or not manifest.get('files'):
        raise ValueError('Unsupported or incomplete result manifest; rebuild results')
    required = {'overview.json', 'coupling_matrix.npy', 'voxel_coordinates.npy', 'voxel_labels.npy',
                'voxel_statistics.npz', 'tract_values.npz', 'matrix_subject_ids.npy', 'analysis_settings.json'}
    if not required.issubset(manifest['files']):
        raise ValueError('Manifest omits required analysis files')
    for name, expected in manifest['files'].items():
        if Path(name).name != name or sha256(root/name) != expected:
            raise ValueError(f'Output hash mismatch: {name}; rebuild results')
    overview = json.loads((root/'overview.json').read_text(encoding='utf-8'))
    subjects, meta = overview['subjects'], overview['meta']
    ids = np.array([s['id'] for s in subjects])
    if not np.array_equal(np.load(root/'matrix_subject_ids.npy', allow_pickle=False), ids):
        raise ValueError('Coupling matrix subject IDs/order do not match overview')
    matrix = np.load(root/'coupling_matrix.npy', mmap_mode='r', allow_pickle=False)
    try:
        coords = np.load(root/'voxel_coordinates.npy', allow_pickle=False)
        labels = np.load(root/'voxel_labels.npy', allow_pickle=False)
        shape = np.asarray(meta['shape'])
        if (matrix.shape != (len(ids), len(coords)) or coords.shape != (matrix.shape[1], 3) or
                labels.shape != (matrix.shape[1],) or not np.issubdtype(coords.dtype, np.integer) or
                len(np.unique(coords, axis=0)) != len(coords) or np.any(coords < 0) or np.any(coords >= shape) or
                not np.isfinite(matrix).all() or np.any(matrix == 0) or
                not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0) or
                meta['n_subjects'] != len(ids) or meta['n_voxels'] != len(coords)):
            raise ValueError('Invalid common-mask matrix, coordinates, labels, or metadata')
        with np.load(root/'tract_values.npz', allow_pickle=False) as features:
            build_report(overview, features)
            expected_labels = set(int(t['label']) for t in overview['tracts'])
            if expected_labels != set(np.unique(labels))-{0}:
                raise ValueError('Spatial and regional labels differ')
            ages = [s['age'] for s in subjects]
            regional = np.concatenate([features['mean'], features['median']], axis=1)
            fits = associations(regional, ages)
            for j, label in enumerate(features['labels']):
                cols = labels == label
                values = np.asarray(matrix[:, cols], dtype=float)
                for metric, actual in [('mean', values.mean(1)), ('median', np.median(values, axis=1))]:
                    np.testing.assert_allclose(features[metric][:, j], actual, rtol=1e-12, atol=1e-12,
                                               err_msg=f'{label} {metric} does not match voxel matrix')
                    tract = next(t for t in overview['tracts'] if t['label'] == label)
                    if tract['voxel_count'] != int(cols.sum()):
                        raise ValueError('Incorrect regional voxel count')
                    position = j+(len(features['labels']) if metric == 'median' else 0)
                    for key, expected in tract['stats'][metric].items():
                        actual = fits[key][position]
                        if expected is None:
                            if np.isfinite(actual):
                                raise ValueError(f'Regional {key} is unexpectedly null')
                        elif isinstance(expected, str):
                            if actual != expected:
                                raise ValueError(f'Regional {key} differs')
                        else:
                            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        with np.load(root/'voxel_statistics.npz', allow_pickle=False) as stored:
            if any(stored[k].shape != (len(coords),) for k in stored.files):
                raise ValueError('Voxel statistic dimensions differ')
            # Refit in bounded chunks rather than trusting signed files alone.
            fresh = associations(matrix, ages)
            for key in fresh:
                if key == 'status':
                    np.testing.assert_array_equal(stored[key], fresh[key])
                else:
                    np.testing.assert_allclose(stored[key], fresh[key], rtol=1e-10, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(stored['q'], bh(stored['p']), equal_nan=True)
        return manifest
    finally:
        matrix._mmap.close()
