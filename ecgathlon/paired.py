"""Paired differences conditional on the same corpus, first run minus second."""

import csv
from pathlib import Path

from .placar import qi
from .protocolo import write
from .runner import canonical, validate
from .scoring import official


def compare(data, first, second, out, bootstrap=2000):
    if not 0 <= bootstrap <= 10000:
        raise ValueError("Use 0 to 10000 draws")
    validate(data, first)
    validate(data, second)
    g = data.gold()
    a, b = {}, {}
    # Both calls have the same row ordering, reference support, seed and weights.
    official(g, first, bootstrap, collect=a)
    official(g, second, bootstrap, collect=b)
    diffs = {
        v: {k: qi(z - b[v][k]) if z is not None else None for k, z in d.items()}
        for v, d in a.items()
    }
    submission = lambda rr: canonical(sorted(rr, key=lambda r: (r["id"], r["vista"])))
    obj = dict(
        split=data.split,
        input=data.fingerprint,
        first=submission(first),
        second=submission(second),
        bootstrap=bootstrap,
        seed=1024,
        units="points, first minus second",
        differences=diffs,
    )
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    write(out / "paired.json", obj)
    with (out / "paired.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["condition", "event", "first_minus_second", "lower95", "upper95"]
        )
        for v, d in diffs.items():
            for k, z in d.items():
                writer.writerow([v, k] + ((z or []) + [None] * 3)[:3])
    print(
        data.split,
        "| first minus second (points)",
        diffs["indice"]["geral"],
        "| paired.csv",
    )
    return obj
