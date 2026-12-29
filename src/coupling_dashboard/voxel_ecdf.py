"""Mean subject voxel ECDF and pointwise between-subject variance/SD."""
import numpy as np

from .group_statistics import GROUPS, age_groups
from .subject_distributions import summarize_subject_means


def voxel_auc_bounds(values):
    """Same full-range endpoints as the default voxel ECDF plot."""
    lo, hi = float(values.min()), float(values.max())
    margin = max(hi-lo, abs(lo), 1.0)*.01
    return lo-margin, hi+margin


def summarize_subject_auc(values, ages, bounds=None):
    """Integrate each subject's exact voxel step ECDF over common [lo, hi].

    Integral of 1{x >= v} is hi - clip(v, lo, hi). Averaging these
    integrals across a subject's voxels is exact (no sampled-grid error).
    """
    values = np.asarray(values, dtype=np.float64)
    groups = age_groups(ages)
    if (values.ndim != 2 or values.shape[0] != len(groups) or
            not values.shape[0] or not values.shape[1] or not np.isfinite(values).all()):
        raise ValueError('Need a nonempty finite subject x voxel matrix, one age per row')
    lo, hi = voxel_auc_bounds(values) if bounds is None else map(float, bounds)
    span = hi-lo
    if not np.isfinite([lo, hi, span]).all() or span <= 0:
        raise ValueError('AUC bounds must be finite with positive width')
    raw = np.mean(hi - np.clip(values, lo, hi), axis=1)
    normalized = np.clip(raw / span, 0., 1.)
    summaries = summarize_subject_means(normalized, ages)['groups']
    for g in summaries:
        sample = raw[g['subject_indices']]
        g['mean_raw_auc'] = float(sample.mean()) if len(sample) else None
        g['sd'] = float(np.std(g['values'], ddof=1)) if len(sample) > 1 else None
    return dict(bounds=[lo, hi], width=span, raw_auc=raw.tolist(),
                normalized_auc=normalized.tolist(), groups=summaries,
                unit='normalized area (0–1)', raw_unit='coupling units',
                method='exact integral of each subject voxel ECDF; equal subject weights')


def summarize_voxel_ecdf(values, ages, thresholds=None):
    """Each row is one person; columns are fixed voxels in the same label.

    F_i(x) = count(voxel coupling <= x) / number of voxels for subject i.
    Return mean_i F_i(x), sample variance and SD in each age group.
    Variance has squared-proportion units; it is not added to the mean.
    """
    values = np.asarray(values, dtype=np.float64)
    groups = age_groups(ages)
    if (values.ndim != 2 or values.shape[0] != len(groups) or
            not values.shape[0] or not values.shape[1] or not np.isfinite(values).all()):
        raise ValueError('Need a nonempty finite subject x voxel matrix, one age per row')
    if thresholds is None:
        lo, hi = float(values.min()), float(values.max())
        lower, upper = voxel_auc_bounds(values)
        # Uniform thresholds preserve the full range; quantiles resolve the body
        # when a few extreme values stretch the horizontal axis. No values drop.
        thresholds = np.unique(np.r_[lower, np.linspace(lo, hi, 257),
                                     np.quantile(values, np.linspace(0, 1, 257)), upper])
        grid_method = 'Union of 257 uniform and 257 pooled-quantile thresholds, plus outside endpoints'
    else:
        thresholds = np.asarray(thresholds, dtype=float)
        grid_method = 'Explicit thresholds'
    if (thresholds.ndim != 1 or len(thresholds) < 2 or
            not np.isfinite(thresholds).all() or np.any(np.diff(thresholds) <= 0)):
        raise ValueError('Thresholds must be finite, strictly increasing, with at least 2 entries')
    curves = np.stack([np.searchsorted(np.sort(row), thresholds, side='right')/len(row)
                       for row in values])
    summaries = []
    for i, name in enumerate(GROUPS):
        sample = curves[groups == i]
        n = len(sample)
        summaries.append(dict(group=name, n=n,
                              mean=sample.mean(axis=0).tolist() if n else None,
                              variance=sample.var(axis=0, ddof=1).tolist() if n > 1 else None,
                              sd=sample.std(axis=0, ddof=1).tolist() if n > 1 else None))
    return dict(thresholds=thresholds.tolist(), groups=summaries,
                n_voxels_per_subject=values.shape[1], n_subjects=values.shape[0],
                unit='fraction of voxels with coupling <= threshold within each subject and label',
                sd_definition='pointwise sample SD across subjects in the age group (ddof=1)',
                variance_definition='pointwise sample variance across subjects (ddof=1); SD squared',
                variance_unit='proportion squared',
                equal_subject_weight=True, grid_method=grid_method,
                all_values_retained=True, subject_auc=summarize_subject_auc(values, ages,
                    bounds=(thresholds[0], thresholds[-1])))
