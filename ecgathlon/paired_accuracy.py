"""Experimental paired accuracy. Read docs/paired-accuracy.md before use."""

import argparse
import json
from math import exp, fsum

from .placar import index
from .protocolo import COR, SETS, TOL, VIEWS, distance, rows
from .scoring import validate
from .skill_v2 import INTERPRETATION, MEASUREMENT, _panel


def loss(field, answer, target):
    """Unit-bounded metric. Invalid values are removed by placar.index upstream."""
    if answer is None:
        return 1.0
    if field in TOL:
        e = distance(answer, target, field)
        return e / (TOL[field] + e)
    if field in SETS:
        a, b = set(answer), set(target)
        return len(a ^ b) / max(1, len(a | b))  # Jaccard distance
    if field in ("IAM", "OMI"):
        return abs(answer - target)
    return float(answer != target)


def _observations(field, a, b, x, y):
    # Pair means of own error, crossed error, reference distance and coverage.
    return (
        (loss(field, x, a) + loss(field, y, b)) / 2,
        (loss(field, x, b) + loss(field, y, a)) / 2,
        loss(field, a, b),
        ((x is not None) + (y is not None)) / 2,
    )


def _average(vectors):
    items = list(vectors)
    if not items:
        raise ValueError("Empty reference block")
    return tuple(fsum(column) / len(items) for column in zip(*items))


def _plan(panel, events):
    # Fields, blocks and events have fixed nested weights, as in the prototype.
    terms = []
    for _, blocks in events:
        for _, fields in blocks:
            active = {
                k: [j for j in range(0, len(panel), 2) if k in panel[j]["alvo"]]
                for k in fields
            }
            active = {k: v for k, v in active.items() if v}
            if not active:
                raise ValueError("Unsupported block")
            for k, ids in active.items():
                weight = 1 / (len(events) * len(blocks) * len(active) * len(ids))
                for j in ids:
                    a, b = panel[j:j+2]
                    terms.append((weight, k, a["id"], b["id"], a["alvo"][k], b["alvo"][k]))
    return terms


def _domain(plan, pred):
    vectors = []
    for weight, k, i, j, a, b in plan:
        z = _observations(k, a, b, pred[i].get(k), pred[j].get(k))
        vectors.append(tuple(weight * v for v in z))
    return tuple(fsum(col) for col in zip(*vectors))


def _coronary(trios, pred):
    infarct, occlusion = [], []
    for trio in trios:
        a, b, c = (pred[trio[k]["id"]] for k in COR)
        for mi in (b, c):
            infarct.append(_observations(
                "IAM", 0, 1, 1 - a["sem_iam"] if a else None,
                1 - mi["sem_iam"] if mi else None,
            ))
        occlusion.append(_observations("OMI", 0, 1, b.get("omi"), c.get("omi")))
    return _average(infarct), _average(occlusion)


def component(v, *, min_gap):
    """A uses only own loss. C is an exact-null diagnostic, never a bonus."""
    own, cross, gap, coverage = v
    if not 0 < min_gap <= 1 or not min_gap <= gap <= 1:
        raise ValueError("Invalid floor or insufficient reference distance")
    if not all(0 <= z <= 1 for z in (own, cross, coverage)):
        raise ValueError("Invalid loss or coverage")
    return dict(
        own=own, cross=cross, gap=gap, coverage=coverage,
        accuracy=100 * (1 - 2 * own / gap),
        contrast=100 * (cross - own) / gap,
    )


def sign_bound(terms):
    """Conservative p-value under independent, fair pair orientations."""
    terms = list(terms)
    total = fsum(terms)
    if total <= 0:
        return 1.0
    scale = max(map(abs, terms))
    return exp(-0.5 * (total / scale) ** 2 / fsum((z / scale) ** 2 for z in terms))


def _specificity(plan, lookup):
    # One sign per patient pair, shared by all four views and all included fields.
    contributions = {}
    for weight, k, i, j, a, b in plan:
        if k in ("fc_bpm", "rr_ms", "qt_ms", "qtcf_ms"):
            continue
        terms = contributions.setdefault((i, j), [])
        for view in VIEWS:
            x, y = lookup[i, view].get(k), lookup[j, view].get(k)
            own, cross, _, _ = _observations(k, a, b, x, y)
            terms.append(weight * (cross - own) / len(VIEWS))
    z = [fsum(terms) for terms in contributions.values()]
    return dict(nonzero_pairs=sum(t != 0 for t in z), p_bound=sign_bound(z))


def evaluate(gold, predictions, *, min_gap):
    """Score one complete frozen submission. Each roster has fixed support."""
    validate(gold, predictions)
    lookup = index(predictions, gold)
    panel, trios, masked = _panel(gold)
    plans = [_plan(panel, events) for events in (MEASUREMENT, INTERPRETATION)]
    results = {}
    for view in VIEWS:
        pred = {r["id"]: lookup[r["id"], view] for r in gold}
        m, j = (_domain(plan, pred) for plan in plans)
        mi, omi = _coronary(trios, pred)
        # The four noncoronary event families and two binary tasks have
        # equal weight in the interpretation loss and reference distance.
        i = _average([j] * len(INTERPRETATION) + [mi, omi])
        results[view] = {
            "M": component(m, min_gap=min_gap),
            "I": component(i, min_gap=min_gap),
        }
    cells = [cell for view in results.values() for cell in view.values()]
    return {
        "version": "paired-accuracy-draft", "eligibility": "not_assessed",
        "pairs": len(panel) // 2, "trios": len(trios), "masked_fields": masked,
        "min_gap": min_gap, "views": results,
        "nonrate_screen": _specificity(plans[0], lookup),
        **{metric: fsum(c[metric] for c in cells) / len(cells)
           for metric in ("accuracy", "contrast", "coverage")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold")
    parser.add_argument("predictions")
    parser.add_argument("--min-gap", type=float, required=True)
    opts = parser.parse_args()
    report = evaluate(rows(opts.gold), rows(opts.predictions), min_gap=opts.min_gap)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
