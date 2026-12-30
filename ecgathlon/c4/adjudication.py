"""Independent reader agreement and blinded dispute queue. Never changes a study key."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..runner import read_submission
from .development import delta
from .evaluation import _cases
from .lock import hashfile, need, read
from .metrics import MEAS, SCALE


def read_form(path, cases):
    rows = read_submission(path)
    need(set(_cases(rows)) == set(cases), "All assigned cases must be returned once")
    need(
        all(set(r) == {"case", "reader", "values", "reason"} for r in rows),
        "Unexpected field in review",
    )
    tokens = {r["reader"] for r in rows}
    need(
        len(tokens) == 1 and all(type(t) is str and t.strip() for t in tokens),
        "One pseudonymous assessor per file",
    )
    for r in rows:
        need(
            type(r["values"]) is list and len(r["values"]) == 4,
            "Expected four measurements",
        )
        for j, x in enumerate(r["values"]):
            if x is None:
                need(
                    r["reason"] in ("unreadable", "uncertain", "not_measurable"),
                    "Specify a coded reason for missing values",
                )
            else:
                need(
                    type(x) in (float, int)
                    and np.isfinite(x)
                    and (0 < x < 1000 if j < 3 else abs(x) <= 180),
                    "Review measurement or units",
                )
        if None not in r["values"]:
            need(r["reason"] is None, "Complete measurements require a null reason")
    table = {r["case"]: r["values"] for r in rows}
    return tokens.pop(), np.asarray([table[k] for k in cases], dtype=float)


def agreement(cases, a, b):
    if a.shape != b.shape or a.shape != (len(cases), 4):
        raise ValueError("Reader shape mismatch")
    err = delta(a, b)
    valid = np.isfinite(err)
    flag = ~valid | (err > SCALE)
    counts = {}
    for j, name in enumerate(MEAS):
        vals = err[valid[:, j], j]
        counts[name] = dict(
            both=int(len(vals)),
            missing=int(len(a) - len(vals)),
            mean_absolute_difference=float(vals.mean()) if len(vals) else None,
            median_absolute_difference=float(np.median(vals)) if len(vals) else None,
            within=int((vals <= SCALE[j]).sum()),
        )
    ids = [case for case, row in zip(cases, flag) if row.any()]
    return dict(n=len(cases), review_count=len(ids), fields=counts), ids


def review(manifest, one, two, out, third=None):
    cases = _cases(read(manifest))
    i, a = read_form(one, cases)
    j, b = read_form(two, cases)
    need(i != j, "Same assessor twice")
    report, ids = agreement(cases, a, b)
    report["inputs"] = [hashfile(p) for p in (manifest, one, two)]
    report["remaining"] = len(ids)
    if third:
        need(ids, "No disputed cases")
        k, c = read_form(third, ids)
        need(k not in (i, j), "Third reader must be independent")
        report["remaining"] = int((~np.isfinite(c)).any(axis=1).sum())
        report["inputs"].append(hashfile(third))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / "agreement.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (out / "review.jsonl").write_text(
        "".join(json.dumps(dict(case=x)) + "\n" for x in ids)
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "one", "two", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--third", type=Path)
    review(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
