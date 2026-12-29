import numpy as np
from scipy.stats import rankdata


def auc(y, p):
    y = np.asarray(y, int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if min(n1, n0) == 0:
        return None
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ci_auc(y, p, b=2000):
    rng = np.random.default_rng(5443)
    y, p = np.asarray(y), np.asarray(p)
    if np.unique(y).size < 2:
        return None
    g = [np.flatnonzero(y == i) for i in [0, 1]]
    scores = []
    for _ in range(b):
        z = np.concatenate([rng.choice(a, len(a), replace=True) for a in g])
        scores.append(auc(y[z], p[z]))
    return np.quantile(scores, [0.025, 0.975]).tolist()
