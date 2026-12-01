"""Normal probability plots for one observation per subject."""
import numpy as np
from scipy.stats import probplot


def normal_qq(values):
    sample = np.asarray(values, dtype=float)
    if sample.ndim != 1 or not np.isfinite(sample).all():
        raise ValueError('Normal probability plot requires a finite 1-D sample')
    n = int(sample.size)
    result = dict(n=n, r=None, points=[], fit=None, reason=None)
    if n < 3:
        return dict(result, reason='too_few')
    theoretical, observed = probplot(sample, dist='norm', fit=False)
    result['points'] = np.column_stack((theoretical, observed)).tolist()
    if observed[0] == observed[-1]:
        return dict(result, reason='constant')
    r = float(np.corrcoef(theoretical, observed)[0, 1])
    slope = r * observed.std() / theoretical.std()
    result.update(r=r, fit=[float(slope), float(observed.mean() - slope * theoretical.mean())])
    return result
