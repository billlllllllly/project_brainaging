"""Build every dashboard result directly from registered subject NIfTI images.

No resampling, subject exclusion, voxel pooling for inference, or imputation.
The common mask is the intersection of finite nonzero voxels across subjects.
"""
import argparse
import csv
import json
import re
import sys
import platform
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy

from .associations import associations, scalar_stats
from .group_statistics import GROUPS, age_groups, csv_text, write_report
from .validation import sha256, validate_results

PROJECT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT.parent


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def grid_matches(image, reference, name):
    if len(image.shape) != 3 or image.shape != reference.shape or not np.allclose(
            image.affine, reference.affine, atol=1e-5, rtol=0):
        raise ValueError(f'Image grid differs from atlas: {name}')
    for getter in (image.get_qform, image.get_sform):
        form, code = getter(coded=True)
        if code and not np.allclose(form, reference.affine, atol=1e-5, rtol=0):
            raise ValueError(f'Coded qform/sform differs from atlas: {name}')


def read_subjects(data_dir, age_csv):
    ages = {}
    with age_csv.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'subject_id', 'label'}.issubset(reader.fieldnames or []):
            raise ValueError('Age CSV requires subject_id and label (age) columns')
        for row in reader:
            subject = row['subject_id'].strip()
            if not subject or subject in ages:
                raise ValueError('Empty or duplicate subject ID in age CSV')
            ages[subject] = float(row['label'])
    files = sorted(p for p in data_dir.iterdir() if p.is_file() and p.name.lower().endswith(('.nii', '.nii.gz')))
    subjects, seen = [], set()
    for path in files:
        match = re.search(r'sub-(ACN\d+)', path.name)
        if not match or match[1] not in ages or match[1] in seen:
            raise ValueError(f'Unmatched or duplicated subject image: {path.name}')
        seen.add(match[1])
        subjects.append(dict(id=match[1], age=ages[match[1]], path=str(path.resolve())))
    if len(subjects) < 3:
        raise ValueError('At least three subject images required')
    age_groups([s['age'] for s in subjects])
    return subjects, sorted(set(ages)-seen)


def save_nifti(output, name, values, mask, reference, binary=False):
    dtype = np.uint8 if binary else np.float64
    volume = np.zeros(mask.shape, dtype=dtype) if binary else np.full(mask.shape, np.nan, dtype=dtype)
    volume[mask] = values
    image = nib.Nifti1Image(volume, reference.affine)
    image.set_sform(reference.affine, code=2)
    image.set_qform(reference.affine, code=2)
    nib.save(image, output/name)


def build(data_dir, age_csv, atlas_path, xml_path, output, make_plots=True, report_copy=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Refusing to mix runs in a nonempty output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    input_hashes = {str(p.resolve()):sha256(p) for p in (age_csv, atlas_path, xml_path)}
    subjects, unused_ids = read_subjects(data_dir, age_csv)
    atlas = nib.load(atlas_path)
    atlas_values = atlas.get_fdata()
    if (atlas_values.ndim != 3 or not np.isfinite(atlas_values).all() or
            np.any(atlas_values < 0) or not np.array_equal(atlas_values, np.rint(atlas_values))):
        raise ValueError('Atlas must be a finite 3-D nonnegative integer image')
    grid_matches(atlas, atlas, str(atlas_path))
    names = {int(n.attrib['index']):(n.text or '').strip()
             for n in ET.parse(xml_path).findall('./data/label')}
    common = np.ones(atlas.shape, dtype=bool)
    audit = []
    for i, subject in enumerate(subjects):
        path = Path(subject['path'])
        image = nib.load(path)
        grid_matches(image, atlas, path.name)
        values = image.get_fdata(dtype=np.float64, caching='unchanged')
        valid = np.isfinite(values) & (values != 0)
        common &= valid
        subject['sha256'] = sha256(path)
        audit.append(dict(subject_id=subject['id'], age=subject['age'],
                          finite_nonzero_voxels=int(valid.sum()),
                          zero_voxels=int((values == 0).sum()),
                          nonfinite_voxels=int((~np.isfinite(values)).sum())))
        if i % 100 == 0 or i+1 == len(subjects):
            print(f'Coverage {i+1}/{len(subjects)}; common voxels so far={common.sum()}', flush=True)
    if not common.any():
        raise ValueError('No finite nonzero voxel is shared by all subjects')
    coords = np.argwhere(common).astype(np.int32)
    labels = atlas_values[common].astype(np.int16)
    tract_labels = np.unique(labels[labels > 0])
    if not len(tract_labels) or any(int(label) not in names for label in tract_labels):
        raise ValueError('No named atlas labels survive the common mask')
    # float64 avoids lossy cache conversion and makes all displayed/exported values consistent.
    matrix = np.lib.format.open_memmap(output/'coupling_matrix.npy', mode='w+', dtype=np.float64,
                                       shape=(len(subjects), len(coords)))
    for i, subject in enumerate(subjects):
        path = Path(subject['path'])
        if sha256(path) != subject['sha256']:
            raise ValueError(f'Input changed during analysis: {path.name}')
        matrix[i] = nib.load(path).get_fdata(dtype=np.float64, caching='unchanged')[common]
        if i % 200 == 0 or i+1 == len(subjects):
            print(f'Extract {i+1}/{len(subjects)}', flush=True)
    matrix.flush()
    ages = np.array([s['age'] for s in subjects])
    ids = np.array([s['id'] for s in subjects])
    np.save(output/'matrix_subject_ids.npy', ids, allow_pickle=False)
    np.save(output/'voxel_coordinates.npy', coords, allow_pickle=False)
    np.save(output/'voxel_labels.npy', labels, allow_pickle=False)
    features = {key:np.empty((len(subjects), len(tract_labels))) for key in ('mean', 'median', 'iqr')}
    for j, label in enumerate(tract_labels):
        values = np.asarray(matrix[:, labels == label])
        features['mean'][:, j] = values.mean(1)
        features['median'][:, j] = np.median(values, axis=1)
        features['iqr'][:, j] = np.diff(np.quantile(values, [.25, .75], axis=1), axis=0)[0]
    np.savez_compressed(output/'tract_values.npz', labels=tract_labels, subject_ids=ids, **features)
    print('Fit voxel and regional OLS/HC3 models', flush=True)
    voxel_stats = associations(matrix, ages)
    np.savez_compressed(output/'voxel_statistics.npz', **voxel_stats)
    # One joint family: all labels x mean/median, not one family per metric.
    regional_stats = associations(np.concatenate([features['mean'], features['median']], axis=1), ages)
    groups = age_groups(ages)
    meta = dict(n_subjects=len(subjects), n_voxels=len(coords), n_tracts=len(tract_labels),
                age_min=float(ages.min()), age_max=float(ages.max()), shape=list(atlas.shape),
                affine=atlas.affine.tolist(), groups={g:int(np.sum(groups == i)) for i,g in enumerate(GROUPS)},
                fdr_voxel_family_size=len(coords), fdr_tract_family_size=2*len(tract_labels),
                notes=['每人一列；同一共同遮罩；未重採樣、平滑、補值或刪除受試者。',
                       'OLS/HC3；p 與 95% CI 使用標準常態近似；未調整共變項。',
                       '共同遮罩為所有影像有限且非零位置的交集；真零與缺失填零尚無法區分。',
                       '常數位置以 r=0、p=q=1 記錄並標記 constant；其 r 實際無法定義。',
                       '零殘差的非恆定線性關係保留斜率；推論值為 null 並標記原因。',
                       '橫斷面探索關聯；非因果、縱向老化或獨立腦齡預測成績。'])
    tracts, regional_rows = [], []
    for j, label in enumerate(tract_labels):
        points = coords[labels == label]
        center = points[np.argmin(np.sum((points-points.mean(0))**2, axis=1))].tolist()
        t = dict(label=int(label), name=names[int(label)], voxel_count=len(points), center_ijk=center, stats={})
        for metric, position in [('mean', j), ('median', j+len(tract_labels))]:
            t['stats'][metric] = scalar_stats(regional_stats, position)
            regional_rows.append(dict(label=int(label), name=t['name'], metric=metric, **t['stats'][metric]))
        tracts.append(t)
    display_groups = ('50–59','60–69','70–79','80+')
    overview = dict(meta=meta, subjects=[dict(id=s['id'], age=s['age'], group=display_groups[groups[i]])
                                       for i,s in enumerate(subjects)], tracts=tracts)
    save_json(output/'overview.json', overview)
    settings = dict(schema_version=1, generated_utc=datetime.now(timezone.utc).isoformat(),
                    model='coupling = intercept65 + slope10 * ((age-65)/10) + error',
                    inference='OLS HC3 covariance; two-sided normal asymptotic p and 95% CI',
                    missing_policy='No imputation/exclusion of subjects; global finite nonzero intersection mask',
                    dtype='float64', fdr='BH separately for all voxels and all label x mean/median models',
                    mask_sha256=__import__('hashlib').sha256(common.tobytes()).hexdigest(),
                    inputs=input_hashes, unused_age_csv_ids=unused_ids, meta=meta,
                    versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, nibabel=nib.__version__),
                    plots_generated=bool(make_plots), command=sys.argv,
                    source_code_sha256={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')})
    save_json(output/'analysis_settings.json', settings)
    (output/'subject_manifest.csv').write_text(csv_text(subjects), encoding='utf-8', newline='')
    (output/'subject_coverage_audit.csv').write_text(csv_text(audit), encoding='utf-8', newline='')
    (output/'tract_age_associations.csv').write_text(csv_text(regional_rows), encoding='utf-8', newline='')
    feature_rows = []
    for i,s in enumerate(subjects):
        row = dict(subject_id=s['id'], age=s['age'])
        row.update({f'label_{int(label):02}_{metric}':float(features[metric][i,j])
                    for j,label in enumerate(tract_labels) for metric in features})
        feature_rows.append(row)
    (output/'subject_tract_features.csv').write_text(csv_text(feature_rows), encoding='utf-8', newline='')
    xyz = nib.affines.apply_affine(atlas.affine, coords)
    with (output/'voxel_age_associations.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['index','i','j','k','x_mm','y_mm','z_mm','label',*voxel_stats])
        writer.writeheader()
        for i,(ijk,mm,label) in enumerate(zip(coords,xyz,labels)):
            writer.writerow(dict(index=i, **dict(zip(('i','j','k'),map(int,ijk))),
                                 **dict(zip(('x_mm','y_mm','z_mm'),map(float,mm))),
                                 label=int(label), **scalar_stats(voxel_stats,i)))
    for filename, key in [('voxel_age_slope_per10y.nii','slope10'),('voxel_age_pearson_r.nii','r'),
                          ('voxel_age_p_hc3.nii','p'),('voxel_age_q_fdr.nii','q'),
                          ('voxel_mean_coupling.nii','mean'),('voxel_valid_n.nii','n')]:
        save_nifti(output, filename, voxel_stats[key], common, atlas)
    save_nifti(output, 'voxel_age_q_lt005_mask.nii', voxel_stats['q'] < .05, common, atlas, binary=True)
    save_nifti(output, 'common_nonzero_mask_100pct.nii', np.ones(len(coords)), common, atlas, binary=True)
    save_nifti(output, 'JHU_labels_common100pct.nii', labels, common, atlas)
    report = write_report(output)
    from .reporting import export_diagnostics, write_analysis_report
    export_diagnostics(output, overview, matrix, labels, features, make_plots=make_plots)
    from .auc_report import export_auc_report
    export_auc_report(output/'subject_auc', overview, matrix, labels, make_plots=make_plots)
    write_analysis_report(output, overview, voxel_stats, report, settings)
    for path, expected in input_hashes.items():
        if sha256(path) != expected:
            raise ValueError(f'Metadata input changed during analysis: {path}')
    manifest = dict(schema_version=1, files={p.name:sha256(p) for p in output.iterdir() if p.is_file()},
                    checks=['SHA256 of every top-level result', 'Subject ID/order and coordinates',
                            'Regional means/medians independently derived from voxel matrix',
                            'All voxel/regional OLS/HC3 models and BH recomputed on load'])
    save_json(output/'validation_manifest.json', manifest)
    validate_results(output)
    matrix._mmap.close()
    if report_copy is not None:
        Path(report_copy).parent.mkdir(parents=True, exist_ok=True)
        Path(report_copy).write_text((output/'analysis_report.md').read_text(encoding='utf-8'), encoding='utf-8')
    print(f'Validated results and report: {output.resolve()}', flush=True)
    return overview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA_ROOT/'masked_wm_data_combined_mask')
    parser.add_argument('--age-csv', type=Path, default=DATA_ROOT/'paitient_age_only.csv')
    parser.add_argument('--atlas', type=Path, default=DATA_ROOT/'JHU_ICMB_labels'/'JHU-ICBM-labels-2mm.nii.gz')
    parser.add_argument('--label-xml', type=Path, default=DATA_ROOT/'JHU_ICMB_labels'/'JHU-labels.xml')
    parser.add_argument('--output-dir', type=Path, default=PROJECT/'outputs'/'coupling_dashboard')
    parser.add_argument('--no-plots', action='store_true', help='Skip batch figures/ZIP; numerical diagnostics still exported')
    parser.add_argument('--report-copy', type=Path, help='Also save the aggregate report to this Markdown path')
    args = parser.parse_args()
    build(args.data_dir, args.age_csv, args.atlas, args.label_xml, args.output_dir,
          make_plots=not args.no_plots, report_copy=args.report_copy)


if __name__ == '__main__':
    main()
