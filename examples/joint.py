"""A supplementary metric. It never changes the versioned index."""

from ecgathlon.protocolo import TOL, distance


def compute(records):
    keys = ["fc_bpm", "qrs_ms", "qt_ms", "eixo_qrs"]
    n = diagnoses = measures = both = 0
    for r in records:
        y, x = r["reference"], r["prediction"]
        if not y.get("cinc") or any(k not in y for k in keys):
            continue
        n += 1
        dx = set(x.get("cinc", [])) == set(y["cinc"])
        ok = all(k in x and distance(x[k], y[k], k) <= TOL[k] + 1e-8 for k in keys)
        diagnoses += dx
        measures += ok
        both += dx and ok
    return dict(
        eligible=n,
        diagnosis=diagnoses,
        measures=measures,
        both=both,
        fraction=both / n if n else None,
    )
