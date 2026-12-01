"""Complete-case OLS/HC3 with normal inference, matching dashboard methods."""
import numpy as np
from scipy import stats

CRITICAL = stats.norm.ppf(.975)


def bh(p):
    p = np.asarray(p, dtype=float)
    good = np.isfinite(p)
    if p.ndim != 1 or not len(p) or np.any((p[good] < 0) | (p[good] > 1)):
        raise ValueError('BH requires a nonempty 1-D vector of probabilities')
    q = stats.false_discovery_control(np.where(good, p, 1.), method='bh')
    return np.where(good, q, np.nan)


def associations(values, ages, block_size=256):
    y = np.asarray(values)
    age = np.asarray(ages, dtype=float)
    if (y.ndim != 2 or y.shape[0] < 3 or not y.shape[1] or
            age.shape != (y.shape[0],) or not np.isfinite(age).all() or
            not np.isfinite(y).all() or block_size < 1):
        raise ValueError('Need finite subject x feature data and >=3 matched ages')
    x = np.column_stack([np.ones(len(age)), (age-65)/10])
    if np.ptp(age) == 0:
        raise ValueError('Age must vary for regression')
    inverse = np.linalg.inv(x.T @ x)
    leverage = np.sum((x @ inverse)*x, axis=1)
    if np.any(leverage >= 1-1e-12):
        raise ValueError('Unit leverage prevents HC3 estimation')
    weighted_design = (x @ inverse)/(1-leverage[:, None])
    pieces = []
    for start in range(0, y.shape[1], block_size):
        v = np.asarray(y[:, start:start+block_size], dtype=float)
        beta = inverse @ (x.T @ v)
        residual = v-x @ beta
        centered = v-v.mean(axis=0)
        yy = np.sum(centered**2, axis=0)
        constant = np.ptp(v, axis=0) == 0
        zero_residual = (~constant) & (np.sum(residual**2, axis=0) <= 64*np.finfo(float).eps*yy)
        cov00 = np.sum((weighted_design[:, 0, None]*residual)**2, axis=0)
        cov01 = np.sum(weighted_design[:, 0, None]*weighted_design[:, 1, None]*residual**2, axis=0)
        cov11 = np.sum((weighted_design[:, 1, None]*residual)**2, axis=0)
        beta[0, constant] = v[0, constant]
        beta[1, constant] = 0
        cov00[constant] = cov01[constant] = cov11[constant] = 0
        se = np.sqrt(cov11)
        regular = (~constant) & (~zero_residual) & (se > 0)
        p = np.full(v.shape[1], np.nan)
        p[regular] = 2*stats.norm.sf(np.abs(beta[1, regular]/se[regular]))
        p[constant] = 1
        dx = x[:, 1]-x[:, 1].mean()
        r = np.divide(dx @ centered, np.sqrt((dx @ dx)*yy),
                      out=np.zeros(v.shape[1]), where=~constant)
        status = np.where(constant, 'constant', np.where(zero_residual, 'zero_residual_variance', 'ok'))
        low, high = beta[1]-CRITICAL*se, beta[1]+CRITICAL*se
        low[zero_residual] = high[zero_residual] = np.nan
        pieces.append(dict(n=np.full(v.shape[1], len(age), dtype=np.int32),
                           mean=v.mean(0), sd=v.std(0, ddof=1), intercept65=beta[0], slope10=beta[1],
                           r=np.clip(r, -1, 1), p=p, ci_low=low, ci_high=high,
                           cov00=cov00, cov01=cov01, cov11=cov11, constant=constant, status=status))
    result = {key:np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
    result['q'] = bh(result['p'])
    return result


def scalar_stats(arrays, i):
    result = {}
    for key, values in arrays.items():
        value = values[i].item()
        result[key] = None if isinstance(value, float) and not np.isfinite(value) else value
    return result
