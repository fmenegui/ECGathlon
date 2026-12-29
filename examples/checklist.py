"""Exploratory full-credit checks. Every result reports its own denominator."""

from ecgathlon.protocolo import SETS, TOL, distance


def compute(records):
    output = {}
    for r in records:
        if r["task"] != "ECG":
            continue
        pred = r["prediction"]
        for k, y in r["reference"].items():
            result = output.setdefault(k, dict(eligible=0, answered=0, full_credit=0))
            result["eligible"] += 1
            if k not in pred:
                continue
            result["answered"] += 1
            p = pred[k]
            if k in TOL:
                ok = distance(p, y, k) <= TOL[k] + 1e-8
            elif k in SETS:
                ok = set(y) == set(p)
            else:
                ok = y == p
            result["full_credit"] += int(ok)
    return output
