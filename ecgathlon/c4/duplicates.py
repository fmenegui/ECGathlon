"""Restricted duplicate triage across local structured ECG rosters. Never drops a case."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..datasets import resolve
from ..runner import read_submission
from .panels import check_splits


def fingerprint(x):
    # Simple block averaging from 500 Hz to 100 Hz. No data-dependent fitting.
    avg = np.asarray(x, dtype=np.float32).reshape(12, 1000, 5).mean(axis=2)
    avg -= avg.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(avg, axis=1, keepdims=True)
    if (norm < 1e-8).any():
        raise ValueError("Review degenerate decimated lead")
    return avg / norm


def candidates(a, threshold=0.995, block=128):
    """Mean per-lead correlation after centering, at zero lag. Compare only i < j."""
    if (
        not 0 < threshold <= 1
        or not 0 < block
        or a.ndim != 3
        or a.shape[1:] != (12, 1000)
    ):
        raise ValueError("Invalid screen settings")
    flat = a.reshape(len(a), -1)
    for start in range(0, len(a), block):
        score = flat[start : start + block] @ flat.T / 12
        ii, jj = np.where(score >= threshold - 1e-6)
        for i, j in zip(ii + start, jj):
            if i < j:
                yield int(i), int(j), min(1.0, float(score[i - start, j]))


def audit(rosters):
    check_splits(*rosters)
    ids = []
    summary = []
    for n, path in enumerate(rosters):
        for r in read_submission(path):
            ids.append([n, r["case"]])
            with np.load(
                resolve(path.resolve().parent, r["signal"]), allow_pickle=False
            ) as f:
                summary.append(fingerprint(f["signal"]))
    matches = [
        dict(first=ids[i], second=ids[j], similarity=s)
        for i, j, s in candidates(np.stack(summary))
    ]
    return dict(
        n=len(ids),
        pairs_screened=len(ids) * (len(ids) - 1) // 2,
        threshold=0.995,
        lag_samples=0,
        review=matches,
        automatic_exclusions=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rosters", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.rosters)
    with args.out.open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
