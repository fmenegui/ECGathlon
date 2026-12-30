"""Organizer-only locked panel analyses. Outputs are restricted, including small cells."""

import json
from collections import Counter

import numpy as np

from .development import SEED, delta
from .evaluation import _absolute, disjoint_pairs, evaluate, references
from .metrics import EPS, MEAS, SCALE, errors, paired_balanced

BOOT = 10000
BOOT_SEED = 20261231


def scores(z, y, pairs):
    """One value per pair, retaining ties and omitted fields."""
    ix = np.asarray(pairs)
    margin = errors(z[ix], y[ix[:, ::-1]]) - errors(z[ix], y[ix])
    return np.where(margin > EPS, 1.0, np.where(margin < -EPS, 0.0, 0.5)).mean(
        axis=(1, 2)
    )


def contrast(z, control, y, pairs):
    effects = scores(z, y, pairs) - scores(control, y, pairs)
    rng = np.random.default_rng(BOOT_SEED)
    boot = []
    for start in range(0, BOOT, 100):
        ix = rng.integers(0, len(effects), size=(min(100, BOOT - start), len(effects)))
        boot.extend(effects[ix].mean(axis=1))
    a, b = [(delta(v, y) <= SCALE + EPS).all(axis=1) for v in (z, control)]
    return dict(
        C4_difference=float(effects.mean()),
        unit="whole disjoint pair",
        descriptive_percentile_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        draws=BOOT,
        seed=BOOT_SEED,
        M4_difference=float(a.mean() - b.mean()),
        M4_table=dict(
            both=int(sum(a & b)),
            model_only=int(sum(a & ~b)),
            control_only=int(sum(~a & b)),
            neither=int(sum(~a & ~b)),
        ),
    )


def by_category(rows, z, y, field):
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r.get(field) or "unknown", []).append(i)
    return {k: _absolute(z[idx], y[idx]) for k, idx in sorted(groups.items())}


def paired_view(z, y, pairs):
    if not len(pairs):
        return dict(pairs=0, C4=None)
    idx = np.asarray(pairs)
    credits = scores(z, y, pairs)
    return dict(
        pairs=len(pairs),
        C4=float(credits.mean()),
        tied_reference_fields=dict(
            zip(MEAS, (errors(y[idx[:, 0]], y[idx[:, 1]]) <= EPS).sum(axis=0).tolist())
        ),
        coverage=float(np.isfinite(z[idx]).mean()),
    )


def sensitivity(rows, z, y, pairs):
    pairs = np.array(pairs)
    norm = np.array([r["codes"] == ["NORM"] for r in rows])
    result = dict(
        norm_only=paired_view(z, y, pairs[norm[pairs[:, 0]]]),
        other_codes=paired_view(z, y, pairs[~norm[pairs[:, 0]]]),
    )
    site = np.asarray([r["site"] for r in rows])
    result["omit_one_site"] = {
        s: paired_view(z, y, pairs[site[pairs[:, 0]] != s]) for s in sorted(set(site))
    }
    if all(r.get("device") for r in rows):
        variant = [dict(r, site=json.dumps([r["site"], r["device"]])) for r in rows]
        result["match_device"] = paired_view(z, y, disjoint_pairs(variant, seed=SEED))
    if all("source_vectors" in r for r in rows):
        for j in (0, 1):
            alt = references([{"reference": r["source_vectors"][j]} for r in rows])
            result[f"source_{j + 1}"] = paired_view(z, alt, pairs)
    return result


def controls(rows, z, y, pairs, optical=None):
    out = {}
    fixed = np.tile([70.0, 90.0, 400.0, 30.0], (len(y), 1))
    for k, v in (
        ("constant", fixed),
        ("abstention", np.full_like(y, np.nan)),
        ("substitution", y),
        ("optical", optical),
    ):
        if v is None:
            continue
        ix = np.asarray(pairs).ravel()
        p = paired_balanced(v[ix], y[ix], np.arange(len(ix)).reshape(-1, 2))
        out[k] = dict(
            C4=p["estimate"],
            operational=p["operational"],
            coverage=p["coverage"],
            M4=_absolute(v, y)["M4"],
        )
    if optical is not None:
        out["model_minus_optical"] = contrast(z, optical, y, pairs)
    return out


def analyze(rows, z, losses=0, *, assumptions=False, optical=None, study=False):
    """Only a complete study with both assumptions accepted can report conditional inference."""
    y = references(rows)
    z = np.asarray(z, dtype=float).copy()
    if z.shape != y.shape or type(losses) is not int or not 0 <= losses <= len(y):
        raise ValueError("Invalid predictions or transport loss count")
    for v in [z] + ([] if optical is None else [optical]):
        if (
            v.shape != y.shape
            or np.isinf(v).any()
            or (v[:, :3] <= 0).any()
            or (abs(v[:, 3]) > 180).any()
        ):
            raise ValueError("Apply the frozen parser first")
    pairs = disjoint_pairs(rows, seed=SEED)
    if not pairs:
        raise ValueError("No eligible disjoint pairs")
    out = evaluate(rows, z, design="disjoint", seed=SEED)
    primary = out["matched"]
    summary = paired_view(z, y, pairs)
    if not np.isclose(summary["C4"], primary["C4"], atol=1e-12, rtol=0):
        raise ValueError("Pair score disagreement")
    primary["tied_reference_fields"] = summary["tied_reference_fields"]
    complete = 20 * losses <= len(y)
    out.update(
        transport_failures=losses,
        technical_completion=complete,
        inference_released=bool(complete and assumptions and study),
        status="restricted research output, review small cells and complements before sharing",
        sensitivity=sensitivity(rows, z, y, pairs),
        subgroup={k: by_category(rows, z, y, k) for k in ("age_band", "recorded_sex")},
        controls=controls(rows, z, y, pairs, optical),
        code_support=dict(Counter(c for r in rows for c in r["codes"])),
    )
    if not out["inference_released"]:
        primary.pop("p_one_sided")
        primary.pop("ci95_hoeffding")
        if optical is not None:
            info = out["controls"]["model_minus_optical"]
            for k in ("draws", "seed", "descriptive_percentile_95"):
                info.pop(k)
    return out
