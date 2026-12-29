"""Audit coverage, error, discrimination and calibration. One id = one person."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from .metrics import auc, ci_auc


def index(file):
    d = {}
    for line in Path(file).read_text().splitlines():
        a = json.loads(line)
        if a["id"] in d:
            raise ValueError("Duplicate id")
        d[a["id"]] = a
    if not d:
        raise ValueError("Empty input")
    return d


def validate(a, fields):
    if set(a) != set(fields):
        raise ValueError("Invalid fields")
    for k in fields:
        v = a[k]
        if v is None:
            continue
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or not 0 <= v <= (120 if k == "age" else 1)
        ):
            raise ValueError("Invalid value")
    return a


def ci_mean(x):
    rng = np.random.default_rng(1258)
    return np.quantile(
        [np.mean(rng.choice(x, len(x))) for _ in range(2000)], [0.025, 0.975]
    ).tolist()


def summary(keys, preds, compare=None):
    fields = ["p_af365"] if "p_af365" in next(iter(keys.values())) else ["age", "p_f"]
    d = {"n": len(keys)}
    for k in fields:
        ok = [i for i in sorted(keys) if preds[i][k] is not None]
        m = d[k] = dict(valid=len(ok), coverage=len(ok) / len(keys))
        if not ok:
            continue
        y = np.array([keys[i][k] for i in ok])
        p = np.array([preds[i][k] for i in ok])
        if k == "age":
            err = np.abs(p - y)
            m.update(
                mae=err.mean(),
                mae_ci95=ci_mean(err),
                within10=np.mean(err <= 10),
                bias=np.mean(p - y),
                spearman=float(spearmanr(y, p).statistic)
                if np.ptp(p) > 0 and np.ptp(y) > 0
                else None,
            )
            if compare:
                delta = err - np.abs([compare[i][k] - keys[i][k] for i in ok])
                m.update(delta_mae=delta.mean(), delta_mae_ci95=ci_mean(delta))
        else:
            m.update(
                events=int(y.sum()),
                rate=y.mean(),
                auroc=auc(y, p),
                auroc_ci95=ci_auc(y, p),
                ap=float(average_precision_score(y, p)) if y.sum() > 0 else None,
                brier=np.mean((p - y) ** 2),
            )
            if k == "p_f":
                m["accuracy_at_half"] = np.mean((p >= 0.5) == y)
    return d


def subsets(ks, pilot):
    if "p_af365" in next(iter(ks.values())):
        if pilot:
            raise ValueError("no AF pilot")
        return {"af_test": ks}
    s = {"pilot40": {i: v for i, v in ks.items() if v["pilot"]}}
    if not pilot:
        for tag in ("primary", "external", "overlap"):
            s[tag] = {
                i: v for i, v in ks.items() if v["group"] == tag and not v["pilot"]
            }
    return s


def evaluate(keys, preds, pilot=False, compare=None):
    g = subsets(keys, pilot)
    needed = set().union(*(set(z) for z in g.values()))
    if set(preds) != needed:
        raise ValueError(
            f"Expected {len(needed)} exact ids, got {len(preds)}. Use null for abstentions."
        )
    for i, v in preds.items():
        validate(
            {k: r for k, r in v.items() if k != "id"},
            ["p_af365"] if "p_af365" in keys[i] else ["age", "p_f"],
        )
    if compare is not None and not needed <= compare.keys():
        raise ValueError("Incomplete comparator")
    return {tag: summary(s, preds, compare) for tag, s in g.items() if s}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("prediction")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--train-constant")
    a = ap.parse_args()
    keys = index(a.key)
    c = None
    if a.train_constant:
        v = json.loads(Path(a.train_constant).read_text())
        c = {i: v for i in keys}
    print(
        json.dumps(
            evaluate(keys, index(a.prediction), a.pilot, c), indent=2, allow_nan=False
        )
    )
