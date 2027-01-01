"""Separate QRS and axis gates. These routines do not award a certificate."""
from math import log
import numpy as np
from scipy.special import logsumexp
from .verification import sign_flip

BETS = (.05, .15, .35, .65, .9)


def differences(ref, answer):
    """Last axes are patient within pair, then (QRS ms, frontal axis degrees)."""
    y = np.asarray(ref, float)
    x = np.asarray(answer, float)
    if y.shape != x.shape or y.shape[-2:] != (2, 2) or not np.isfinite(y).all():
        raise ValueError("Need equal arrays and finite paired references")
    if np.any(y[..., 0] <= 0) or np.any(abs(y[..., 1]) > 180):
        raise ValueError("Invalid reference")
    valid = np.isfinite(x) & np.stack((x[..., 0] > 0, abs(x[..., 1]) <= 180), -1)
    x = np.where(valid, x, np.nan)

    def loss(a, b):
        err = abs(a-b)
        err[..., 1] = abs((a[..., 1]-b[..., 1]+180) % 360-180)
        return np.nan_to_num(err / (err + [16., 15.]), nan=1.)

    gain = (loss(x, y[..., ::-1, :])-loss(x, y)).mean(axis=-2)
    return gain, loss(y[..., 0, :], y[..., 1, :])


def log_e(gain, gap, margin=.10):
    """Mixture e-value. Last axis indexes independent pairs."""
    g, d = np.asarray(gain, float), np.asarray(gap, float)
    if (g.shape != d.shape or not g.size or not 0 <= margin <= 1
            or not np.all(np.isfinite(g) & (d >= 0) & (d <= 1)
                          & (abs(g) <= d+1.e-9))):
        raise ValueError("Invalid paired contrast")
    return logsumexp([np.log1p(b*(g-margin*d)/(1+margin)).sum(axis=-1)
                      for b in BETS], axis=0)-log(len(BETS))


def lower_ratio(gain, gap, alpha):
    """One-sided lower confidence bound. Return -1 if zero is not rejected."""
    if not 0 < alpha < 1 or np.ndim(gain) != 1:
        raise ValueError("Expected one sample and a valid level")
    if log_e(gain, gap, 0) <= -log(alpha):
        return -1.
    lo, hi = 0., 1.
    for _ in range(36):
        mid = (lo+hi)/2
        if log_e(gain, gap, mid) > -log(alpha):
            lo = mid
        else:
            hi = mid
    return lo


def evaluate_fields(ref, answer, *, family, seed, margin=.10):
    if type(family) is not int or family < 1 or np.ndim(ref) != 3:
        raise ValueError("Need a frozen family size and disjoint pairs")
    alpha = .05/family
    g, d = differences(ref, answer)
    result = {}
    for j, name in enumerate(("qrs", "axis")):
        a, b = g[:,j], d[:,j]
        if b.sum() <= 0:
            raise ValueError("No reference separation")
        lcb = lower_ratio(a, b, alpha)
        flip = sign_flip(100*a, seed=seed)
        result[name] = dict(ratio=float(a.sum()/b.sum()), lower=lcb,
                            sign_p=flip["p"], passed=bool(lcb > margin and flip["p"] <= alpha))
    return result


def exposure_counts(ids, exposure):
    """Custodian-provided pseudonymous keys only. Fail on incomplete linkage."""
    keys = list(ids)
    if (not keys or len(set(keys)) != len(keys)
            or any(not isinstance(k,str) or not k.strip() or k not in exposure for k in keys)):
        raise ValueError("Missing or repeated exposure linkage")
    flags = ("qa", "reason", "instruct", "anterior")
    if any(type(exposure[k].get(f)) is not bool for k in keys for f in flags):
        raise ValueError("Incomplete flags")
    return dict(n=len(keys), flagged=sum(any(exposure[k][f] for f in flags) for k in keys),
                by_source={f:sum(exposure[k][f] for k in keys) for f in flags})


def decide(fields, complete, gains, temporal, paired_success, *, family):
    """One auxiliary observation per patient. No missing patient can be dropped."""
    from .verification import lower
    if type(family) is not int or family < 1:
        raise ValueError("Invalid family")
    alpha = .05 / family
    n = len(complete)
    def check(x, cutoff):
        b = np.asarray(x)
        if b.dtype.kind != 'b' or b.shape != (n,) or not n:
            raise ValueError("Expected nonempty patient indicators")
        return lower(int(b.sum()), n, alpha) > cutoff
    def control(x):
        x = np.asarray(x, float)
        if (x.shape != (n,) or not np.isfinite(x).all() or np.any(abs(x)>100)):
            raise ValueError("Expected patient gains in points")
        return bool(x.mean() >= 2 and check(x > 2, .50))
    flags = dict(coverage=check(complete,.95), temporal=check(temporal,.80),
                 within=check(paired_success,.80))
    for key in ('constant','age_sex','blank'):
        flags[key] = control(gains[key])
    for field in ('qrs','axis'):
        flags[field] = (fields[field]['lower'] > .10
                        and fields[field]['sign_p'] <= alpha)
    return dict(statistical_pass=all(flags.values()), checks=flags)
