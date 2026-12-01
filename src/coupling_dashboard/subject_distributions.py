"""Four-group distributions of one regional mean coupling value per subject."""
import numpy as np

from .group_statistics import GROUPS, age_groups


def summarize_subject_means(values, ages):
    values = np.asarray(values, dtype=float)
    groups = age_groups(ages)
    if values.ndim != 1 or values.shape != groups.shape or not np.isfinite(values).all():
        raise ValueError('One finite regional mean coupling value is required per subject')
    result = []
    for i, name in enumerate(GROUPS):
        indices = np.flatnonzero(groups == i)
        sample = values[indices]
        summary = dict(group=name, n=len(sample), subject_indices=indices.tolist(),
                       values=sample.tolist(), mean=None, q1=None, median=None, q3=None,
                       whisker_low=None, whisker_high=None, outside_whiskers=0)
        if len(sample):
            q1, median, q3 = np.quantile(sample, [.25, .5, .75], method='linear')
            iqr = q3-q1
            within = sample[(sample >= q1-1.5*iqr) & (sample <= q3+1.5*iqr)]
            summary.update(mean=float(sample.mean()), q1=float(q1), median=float(median), q3=float(q3),
                           whisker_low=float(within.min()), whisker_high=float(within.max()),
                           outside_whiskers=int(len(sample)-len(within)))
        result.append(summary)
    return dict(metric='subject_regional_mean', n_subjects=len(values), groups=result,
                quantiles='linear interpolation', whiskers='most extreme observations within Q1/Q3 +/- 1.5 IQR',
                point_unit='one subject; y is mean coupling across voxels in the selected label',
                ecdf_unit='cumulative proportion of subjects in the age group', all_subjects_retained=True)
