"""Post hoc specificity check. Each patient is also compared with all other predictions
in the same exact age and sex stratum. No new model call. No impact on official scores.
"""

from collections import defaultdict

import numpy as np

from ecgathlon.protocolo import TOL, distance

CORE = ("fc_bpm", "qrs_ms", "qt_ms", "eixo_qrs")


def utility(y, p):
    return np.array(
        [
            2.0 ** (-((distance(y[k], p[k], k) / TOL[k]) ** 2)) if k in p else 0.0
            for k in CORE
        ]
    )


def compute(records):
    groups = defaultdict(list)
    for r in records:
        y = r["reference"]
        if r["task"] == "ECG" and y.get("cinc") and all(k in y for k in CORE):
            groups[r["age"], r["sex"]].append(r)
    active = [g for k, g in sorted(groups.items()) if len(g) > 1]
    n = sum(map(len, active))
    out = dict(
        n=n,
        groups=len(active),
        singletons=len(groups) - len(active),
        seed=1162,
        draws=2000,
    )
    if not active:
        return dict(out, measurements=None)
    own = []
    other = []
    for g in active:
        mine = np.zeros(4)
        theirs = np.zeros(4)
        for i, r in enumerate(g):
            mine += utility(r["reference"], r["prediction"])
            for j, b in enumerate(g):
                if j != i:
                    theirs += utility(r["reference"], b["prediction"]) / (len(g) - 1)
        own.append(mine)
        other.append(theirs)
    weights = np.random.default_rng(1162).exponential(size=(2000, len(active)))
    denom = weights @ np.asarray(list(map(len, active)))
    own, other = [np.column_stack((a, np.mean(a, axis=1), np.mean(np.asarray(a)[:, 1:], axis=1))) for a in (own, other)]
    ds = 100 * (weights @ (own - other)) / denom[:, None]
    result = {}
    for i, k in enumerate([*CORE, "mean", "mean_no_rate"]):
        a, b = 100 * own[:, i].sum() / n, 100 * other[:, i].sum() / n
        lo, hi = np.quantile(ds[:, i], [0.025, 0.975])
        result[k] = dict(
            own=round(float(a), 5),
            other=round(float(b), 5),
            gap=round(float(a - b), 5),
            lower=round(float(lo), 5) if len(active) > 1 else None,
            upper=round(float(hi), 5) if len(active) > 1 else None,
        )
    return dict(out, measurements=result)
