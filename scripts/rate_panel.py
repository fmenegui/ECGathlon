"""Build private matched development pairs and quantify rate-only specificity."""
import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from ecgathlon.protocolo import TOL, distance

KEYS = ("qrs_ms", "qt_ms", "eixo_qrs")
REQUIRED = (*KEYS, "fc_bpm", "R_V5")


def panel(archive):
    with zipfile.ZipFile(archive) as z:
        def rows(name):
            path, = [p for p in z.namelist() if p.endswith("/dados/treino/"+name+".jsonl")]
            return [json.loads(line) for line in z.read(path).splitlines()]
        items = rows("itens")
        ref = {a["id"]: a["alvo"] for a in rows("gabarito")}
        meta = {a["id"]: a for a in rows("proveniencia")}
    groups = defaultdict(list)
    for a in items:
        key = a["id"]
        if not 1 <= meta[key]["fold"] <= 8:
            raise ValueError("Unexpected fold")
        if ref[key].get("cinc") and all(k in ref[key] for k in REQUIRED):
            groups[a["idade"], a["sexo"]].append(key)
    pairs = []
    rng = np.random.default_rng(20261231)
    for group in sorted(groups):
        ids = sorted(groups[group])
        rng.shuffle(ids)
        pairs.extend(zip(ids[::2], ids[1::2]))
    flat = [key for pair in pairs for key in pair]
    if len({meta[k]["ecg_id"] for k in flat}) != len(flat):
        raise ValueError("Duplicate ECG")
    return pairs, ref


def gaps(pairs, ref):
    # Leave both members out. No age, sex, waveform or test label as predictors.
    rates = np.array([[ref[k]["fc_bpm"] for k in p] for p in pairs])
    target = np.array([[[ref[k][j] for j in KEYS] for k in p] for p in pairs])
    result = defaultdict(list)
    for i, y in enumerate(target):
        keep = np.arange(len(pairs)) != i
        h = rates[keep].ravel()
        fit = target[keep].reshape(-1, 3)
        constant = np.tile(np.median(fit, axis=0), (2, 1))
        design = np.column_stack([np.ones_like(h), h])
        betas = np.linalg.lstsq(design, fit, rcond=None)[0]
        linear = np.column_stack([np.ones(2), rates[i]]) @ betas
        qt_only = constant.copy()
        qt_only[:, 1] = linear[:, 1]
        for name, pred in [("constant", constant), ("rate_to_qt", qt_only),
                           ("rate_to_three", linear), ("oracle", y)]:
            def score(z):
                return np.mean([[2**(-(distance(a,b,k)/TOL[k])**2)
                                 for a,b,k in zip(row, est, KEYS)]
                                for row,est in zip(y,z)],axis=0)
            result[name].append(100*(score(pred)-score(pred[::-1])))
    weights = np.random.default_rng(1024).exponential(size=(2000, len(pairs)))
    weights /= weights.sum(axis=1, keepdims=True)
    summary = {}
    for name, rows in result.items():
        x = np.column_stack([rows, np.mean(rows,axis=1)])
        stats = np.vstack([x.mean(axis=0), np.quantile(weights@x, [.025,.975],axis=0)])
        summary[name] = dict(zip((*KEYS,"mean_no_rate"), stats.T.round(4).tolist()))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit")
    parser.add_argument("private_pairs", type=Path)
    args = parser.parse_args()
    pairs, ref = panel(args.kit)
    out = gaps(pairs, ref)
    args.private_pairs.write_text(json.dumps(pairs))
    print(json.dumps(dict(n_pairs=len(pairs), points_lower_upper=out),indent=2))
