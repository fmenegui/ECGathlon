"""Exploratory four-measure verification. No automatic certification."""
from collections import defaultdict
from random import Random

import numpy as np
from scipy.stats import beta, binom

from .metrics import errors, vector


def draw_pairs(rows, *, seed, count=None, excluded=()):
    """Pre-filter to allowed development records. Exact FC, no rounding."""
    patients, exams, strata = set(), set(), defaultdict(list)
    denied = set(excluded)
    for row in rows:
        pid, key = row["patient"], row["id"]
        if not all(isinstance(x, str) and x.strip() for x in (pid, key)):
            raise ValueError("Need opaque patient and record keys")
        if pid in patients or key in exams or pid in denied:
            raise ValueError("Repeated or excluded patient or record")
        patients.add(pid)
        exams.add(key)
        age, sex = row["age"], row["sex"]
        y = vector(row["alvo"])
        if type(age) is not int or not 0 <= age <= 120 or sex not in ("M", "F"):
            raise ValueError("Invalid matching metadata")
        if np.isfinite(y).all():
            strata[age, sex, y[0]].append(key)
    rng = Random(seed)
    pairs = []
    for k in sorted(strata):
        ids = sorted(strata[k])
        rng.shuffle(ids)
        pairs.extend(zip(ids[::2], ids[1::2]))
    rng.shuffle(pairs)
    if count is not None and (type(count) is not int or not 0 < count <= len(pairs)):
        raise ValueError("Insufficient exact pairs or invalid count")
    return pairs[:count]


def relative(score, blind):
    if not (0 <= score <= 100 and 0 <= blind < 100):
        raise ValueError("Invalid score or baseline with no headroom")
    return 100 * (score - blind) / (100 - blind)


def contributions(pairs, answers, truth):
    """Fixed pair-level losses in points. Missing fields cost one."""
    seen = set()
    def loss(k, ref):
        y = vector(truth[ref])
        if not np.isfinite(y).all():
            raise ValueError("Incomplete reference")
        e = errors(np.asarray(vector(answers[k])), np.asarray(y))[[1, 3]]
        return np.mean(np.nan_to_num(1 - 1 / (1 + e), nan=1.0))
    values = []
    for a, b in pairs:
        if a == b or a in seen or b in seen:
            raise ValueError("Pairs must be disjoint")
        seen.update([a,b])
        values.append(50 * ((loss(a,b)-loss(a,a)) + (loss(b,a)-loss(b,b))))
    return values


def sign_flip(values, *, seed, draws=99999):
    """One-sided paired randomization. Signs are shared across all views per pair."""
    x = np.asarray(values, float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or np.any(abs(x)>100):
        raise ValueError("Need finite differences in points")
    if type(draws) is not int or draws < 1:
        raise ValueError("Invalid number of draws")
    # Integer micro-points ensure a signed permutation and its ties compare exactly.
    z = np.rint(x*1_000_000).astype(np.int64)
    total = int(z.sum())
    z = abs(z[z != 0])
    if len(z) <= 18:
        sums = np.array([0],dtype=np.int64)
        for v in z:
            sums = np.concatenate((sums+v,sums-v))
        p = float(np.mean(sums>=total))
        method = "exact"
    else:
        rng = np.random.default_rng(seed)
        hits = 0
        for start in range(0,draws,1024):
            signs = 2*rng.integers(0,2,(min(draws-start,1024),len(z)),dtype=np.int8)-1
            hits += int(np.sum(signs @ z >= total))
        p = (hits+1)/(draws+1)
        method = "Monte Carlo +1"
    return dict(mean=float(x.mean()), p=p, method=method, pairs=len(x), nonzero=len(z))


def lower(k,n,alpha):
    if not (0 < alpha < 1 and 0 <= k <= n and n > 0):
        raise ValueError("Invalid binomial inputs")
    return float(beta.ppf(alpha,k,n-k+1)) if k else 0.


def joint_cases(qrs, pred):
    """Columns base, ruler/stretch/paper at 0.5 then at 1.25, one row per patient."""
    y, z = np.asarray(qrs,float), np.asarray(pred,float)
    if y.ndim != 1 or z.shape != (len(y),7) or not len(y) or not np.all(np.isfinite(y)&(y>0)):
        raise ValueError("Invalid reference or prediction shape")
    delta = (z[:,1:]-z[:,0,None]).reshape(-1,2,3)
    target = y[:,None,None] * np.array([-.5,.25])[None,:,None]
    correct = abs(delta[:,:,:2]-target)<=abs(target)*.5
    valid = np.isfinite(z)&(z>0)
    arms = np.column_stack((correct.all(1), (abs(delta[:,:,2])<=16).all(1)))
    return arms & valid[:,0,None] & valid[:,1:].reshape(-1,2,3).all(1)


def evidence(qrs,pred,*,family):
    if type(family) is not int or family < 1:
        raise ValueError("Specify the entire preselected model family")
    arms = joint_cases(qrs,pred)
    k,n = int(arms.all(1).sum()),len(arms)
    return dict(n=n,joint=k,arms=arms.sum(0).tolist(),lower=lower(k,n,.05/family),
                p=float(binom.sf(k-1,n,.8)))


def specificity_pass(report, *, family):
    if type(family) is not int or family < 1:
        raise ValueError("Invalid family")
    return report["mean"] >= 2 and report["p"] <= .05/family
