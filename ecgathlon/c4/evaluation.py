"""Score frozen predictions. This module never runs a reader."""

import json
import math
from collections import defaultdict

import numpy as np

from .development import NBOOT, NPERM, SEED, Design, ci, delta, distance_curve
from .metrics import EPS, MEAS, SCALE, concordance, groups, paired_balanced


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def parse(answer):
    """Frozen Dev100 parser. Syntax failures abstain on the entire item."""
    missing = np.full(4, np.nan)
    if not isinstance(answer, dict) or answer.get("stop") != "stop":
        return missing
    try:
        obj = json.loads(answer.get("text"), object_pairs_hook=_unique)
    except (TypeError, ValueError):
        return missing
    if not isinstance(obj, dict) or list(obj) != list(MEAS):
        return missing
    return np.array(
        [
            obj[k]
            if type(obj[k]) is int
            and (0 < obj[k] <= 999 if j < 3 else abs(obj[k]) <= 180)
            else np.nan
            for j, k in enumerate(MEAS)
        ],
        float,
    )


def _stratum(r, paired):
    codes = r["codes"]
    if (
        not isinstance(codes, list)
        or not codes
        or any(not isinstance(x, str) or not x.strip() for x in codes)
        or len(set(codes)) != len(codes)
    ):
        raise ValueError("A complete, non-empty set of unique codes is required")
    if paired:
        if not all(
            isinstance(r.get(k), str) and r[k].strip() for k in ("site", "layout")
        ):
            raise ValueError("Disjoint pairing requires site and layout")
        return (r["site"], r["layout"], tuple(sorted(codes)))
    return tuple(sorted(codes))


def _cases(rows):
    ids = [r["case"] for r in rows]
    if (
        not ids
        or any(not isinstance(i, str) or not i.strip() for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected unique nonempty case identifiers")
    return ids


def disjoint_pairs(rows, seed=SEED):
    """Seeded neighbor matching after sorting opaque IDs, independent of row order."""
    ids = _cases(rows)
    strata = defaultdict(list)
    for i, r in enumerate(rows):
        strata[_stratum(r, True)].append(i)
    rng = np.random.default_rng(seed)
    pairs = []
    for s in sorted(strata):
        order = sorted(strata[s], key=ids.__getitem__)
        rng.shuffle(order)
        pairs.extend(zip(order[::2], order[1::2]))
    return pairs


def decode(rows, answers, track):
    ids = _cases(rows)
    if set(_cases(answers)) != set(ids):
        raise ValueError("Case set mismatch. Include a row even for abstentions")
    lookup = {r["case"]: r for r in answers}
    if track not in ("vision", "agent", "values"):
        raise ValueError("Unknown track")
    z = []
    for case in ids:
        answer = lookup[case]
        if track not in answer:
            raise ValueError("Track missing from submission")
        if track != "values":
            z.append(parse(answer[track]))
            continue
        v = answer[track]
        if not isinstance(v, list) or len(v) != 4:
            raise ValueError("Values must contain four numbers or nulls")
        z.append(
            [
                val
                if type(val) in (int, float)
                and abs(val) < 1.0e100
                and math.isfinite(val)
                else np.nan
                for val in v
            ]
        )
    return np.array(z, float)


def _absolute(z, y):
    err = delta(z, y)
    ok = np.isfinite(z)
    signed = z - y
    signed[:, 3] = (signed[:, 3] + 180) % 360 - 180
    within = err <= SCALE + EPS
    return dict(
        n=len(y),
        coverage=float(ok.mean()),
        complete=int(ok.all(1).sum()),
        M4=int(within.all(1).sum()),
        M4_rate=float(within.all(1).mean()),
        M3=int(within[:, :3].all(1).sum()),
        fields={
            k: dict(
                returned=int(ok[:, j].sum()),
                missing=int((~ok[:, j]).sum()),
                median_absolute_error=float(np.median(err[ok[:, j], j]))
                if ok[:, j].any()
                else None,
                mean_signed_error=float(signed[ok[:, j], j].mean())
                if ok[:, j].any()
                else None,
                coverage=float(ok[:, j].mean()),
                within=float(within[:, j].mean()),
                mae=float(err[ok[:, j], j].mean()) if ok[:, j].any() else None,
            )
            for j, k in enumerate(MEAS)
        },
    )


def references(rows):
    y = np.asarray([r["reference"] for r in rows], dtype=float)
    if (
        y.shape != (len(rows), 4)
        or not np.isfinite(y).all()
        or (y[:, :3] <= 0).any()
        or (abs(y[:, 3]) > 180).any()
        or any(
            type(v) not in (int, float, np.float64, np.float32)
            for r in rows
            for v in r["reference"]
        )
    ):
        raise ValueError(
            "Expected finite positive reference measurements and an axis in [-180,180]"
        )
    return y


def evaluate(
    rows,
    predictions,
    *,
    design="development",
    bootstrap=NBOOT,
    permutations=NPERM,
    seed=SEED,
    curves=False,
):
    """One predeclared prediction per patient. Absolute outcomes retain all patients."""
    _cases(rows)
    if design not in ("development", "disjoint") or min(bootstrap, permutations) < 0:
        raise ValueError("Invalid design or resampling count")
    y = references(rows)
    z = np.array(predictions, dtype=float, copy=True)
    if z.shape != y.shape:
        raise ValueError("Supply exactly four measurements per case")
    z[~np.isfinite(z)] = np.nan
    z[:, :3] = np.where(z[:, :3] > 0, z[:, :3], np.nan)
    z[abs(z[:, 3]) > 180, 3] = np.nan
    out = dict(protocol="C4-dev", design=design, seed=seed, absolute=_absolute(z, y))
    if design == "disjoint":
        if curves:
            raise ValueError("Separation curves are a development diagnostic")
        pairs = disjoint_pairs(rows, seed)
        if not pairs:
            return dict(out, matched=None, excluded=len(y))
        ix = np.asarray(pairs).ravel()
        index = np.arange(len(ix)).reshape(-1, 2)
        est = paired_balanced(z[ix], y[ix], index)
        ceiling = paired_balanced(y[ix], y[ix], index)["estimate"]
        est["C4"] = est.pop("estimate")
        est["C3_no_rate"] = float(np.mean(est["by_field"][1:]))
        est["by_field"] = dict(zip(MEAS, est["by_field"]))
        return dict(
            out, matched=dict(est, n=len(ix), oracle=ceiling), excluded=len(y) - len(ix)
        )

    codes = [_stratum(r, False) for r in rows]
    active = {i for I in groups(codes) if len(I) > 1 for i in I}
    keep = sorted(active)
    out["excluded"] = len(rows) - len(keep)
    if not keep:
        return dict(out, matched=None)
    z, y = z[keep], y[keep]
    d = Design([codes[i] for i in keep], y, bootstrap, permutations, seed)
    sc = d.score(z)
    by = sc["by"]
    b, _, p = d.uncertainty(sc)
    valid = np.isfinite(z)
    c4 = float(by.mean())
    out["matched"] = dict(
        n=len(y),
        strata=len(d.g),
        pairs=len(d.i),
        C4=c4,
        by_field=dict(zip(MEAS, by.tolist())),
        C3_no_rate=float(by[1:].mean()),
        C3=float(by[:3].mean()),
        R=float(concordance(z, y, d.g).mean()),
        coverage=float(valid.mean()),
        complete_four=float(valid.all(1).mean()),
        operational=c4 - (1 - float(valid.mean())) / 2,
        oracle=float(d.score(y)["by"].mean()),
        bootstrap=bootstrap,
        permutations=permutations,
        ci95_bootstrap=ci(b).tolist() if bootstrap else None,
        p_one_sided=p if permutations else None,
    )
    if curves:
        summaries, _, bins = distance_curve(d, sc, "reader")
        out["separation"] = dict(thresholds=summaries, bins=bins)
    return out
