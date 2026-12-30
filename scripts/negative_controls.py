"""Development-only null readers and a prospective synthetic recall probe. No inference."""

import argparse
import json
import secrets
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import binomtest

from ecgathlon.c4.evaluation import decode
from ecgathlon.c4.lock import need
from ecgathlon.c4.panels import validate_case
from ecgathlon.protocolo import VIEWS
from ecgathlon.runner import read_submission, validate


def resample(dev, answers, targets, track, seed):
    """Independent draws with replacement. Never use a study answer as a donor."""
    need(track in ("c4", "events"), "Select a protocol")
    rng = np.random.default_rng(seed)
    key = "case" if track == "c4" else "id"
    source = {r[key] for r in dev}
    dest = {r[key] for r in targets}
    need(
        dev
        and targets
        and len(source) == len(dev)
        and len(dest) == len(targets)
        and not source & dest,
        "Use distinct donor and target aliases",
    )
    for alias in source | dest:
        validate_case(alias)
    ordered = sorted(targets, key=lambda t: t[key])
    if track == "c4":
        z = decode(dev, answers, "values")
        need(
            np.isfinite(z).all()
            and (z[:, :3] > 0).all()
            and (z[:, :3] <= 999).all()
            and (abs(z[:, 3]) <= 180).all(),
            "Invalid donor measurements",
        )
        by = {r[key]: v.tolist() for r, v in zip(dev, z)}
        return [
            dict(case=k, values=by[rng.choice(sorted(source))]) for k in sorted(dest)
        ]
    validate(SimpleNamespace(items=dev), answers)
    by = {(a["id"], a["vista"]): a["resposta"] for a in answers}
    out = []
    for target in ordered:
        choices = sorted(r["id"] for r in dev if r["task"] == target["task"])
        need(choices, "Supply donors for every task")
        donor = rng.choice(choices)
        out.extend(dict(id=target["id"], vista=v, resposta=by[donor, v]) for v in VIEWS)
    validate(SimpleNamespace(items=targets), out)
    return out


def generate(n):
    """Nonce and label pairs for an explicitly controlled exposure experiment."""
    need(n > 0, "Supply a positive number of items per arm")
    key = [
        dict(alias=secrets.token_hex(12), code=secrets.choice("ABCD"), arm=arm)
        for arm in ("exposed", "unexposed")
        for _ in range(n)
    ]
    secrets.SystemRandom().shuffle(key)
    need(len({r["alias"] for r in key}) == len(key), "Unexpected collision")
    return key


def recall(key, observations):
    by = {r["alias"]: r["answer"] for r in observations}
    need(
        len(by) == len(observations) == len(key) == len({r["alias"] for r in key})
        and set(by) == {r["alias"] for r in key},
        "Require one response per tag",
    )
    out = {}
    for arm in ("exposed", "unexposed"):
        rows = [r for r in key if r["arm"] == arm]
        need(
            len(rows) > 0 and all(r["code"] in tuple("ABCD") for r in rows),
            "Missing arm or invalid code",
        )
        hits = sum(r["code"] == by[r["alias"]] for r in rows)
        valid = sum(by[r["alias"]] in tuple("ABCD") for r in rows)
        ci = binomtest(hits, len(rows), 0.25).proportion_ci()
        out[arm] = dict(
            n=len(rows),
            valid=valid,
            hits=hits,
            rate=hits / len(rows),
            descriptive_binomial_95=[float(ci.low), float(ci.high)],
        )
    return out


def save(path, rows):
    with path.open("x") as f:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("random")
    a.add_argument("track", choices=("c4", "events"))
    for k in ("donors", "answers", "targets", "out"):
        a.add_argument(k, type=Path)
    a.add_argument("--seed", type=int, required=True)
    a = sub.add_parser("tags")
    a.add_argument("n", type=int)
    a.add_argument("out", type=Path)
    a = sub.add_parser("recall")
    a.add_argument("key", type=Path)
    a.add_argument("answers", type=Path)
    args = p.parse_args()
    if args.mode == "tags":
        key = generate(args.n)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        save(args.out / "private-key.jsonl", key)
        save(
            args.out / "controlled-exposure.jsonl",
            [
                dict(alias=r["alias"], code=r["code"])
                for r in key
                if r["arm"] == "exposed"
            ],
        )
        save(args.out / "queries.jsonl", [dict(alias=r["alias"]) for r in key])
    elif args.mode == "recall":
        print(
            json.dumps(
                recall(read_submission(args.key), read_submission(args.answers)),
                indent=2,
            )
        )
    else:
        save(
            args.out,
            resample(
                read_submission(args.donors),
                read_submission(args.answers),
                read_submission(args.targets),
                args.track,
                args.seed,
            ),
        )


if __name__ == "__main__":
    main()
