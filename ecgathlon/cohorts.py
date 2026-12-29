"""Organizer-side selection rules. Supply private exclusion sets before drawing a panel."""

from collections import defaultdict
from hashlib import sha256

import numpy as np

from .c4.evaluation import _cases, _stratum


def eligible_ptb(metadata, prior_patients, exposed_patients):
    """Apply the Interpretation 1.1 structured holdout rules to ecg_id-indexed metadata."""
    if not metadata.index.is_unique:
        raise ValueError("Duplicated source exam")
    exclude = set(prior_patients) | set(exposed_patients)
    keep = (
        metadata.patient_id.notna()
        & ~metadata.patient_id.isin(exclude)
        & metadata.age.between(18, 89)
        & metadata.sex.isin([0, 1])
        & metadata.strat_fold.isin([9, 10])
    )
    return metadata[keep].sort_index().drop_duplicates("patient_id", keep="first")


def dev100(candidates, *, seed):
    """Recreate the development sampling rule on a caller-supplied, already exposed pool."""
    _cases(candidates)
    if not seed or len(set(r["patient"] for r in candidates)) != len(candidates):
        raise ValueError("Supply a seed and one record per patient")

    def rank(r, prefix=""):
        return sha256((seed + prefix + r["case"]).encode()).digest()

    groups = defaultdict(list)
    for r in candidates:
        if not r["patient"]:
            raise ValueError("Missing patient token")
        groups[_stratum(r, False)].append(r)
    for g in groups.values():
        g.sort(key=rank)
    selected = groups.pop(("NORM",), [])[:24]
    if len(selected) != 24:
        raise ValueError("Insufficient normal stratum")
    order = sorted(groups, key=lambda c: (-len(groups[c]), c))
    for start in range(0, len(candidates), 4):
        for c in order:
            if len(groups[c]) >= start + 4:
                selected.extend(groups[c][start : start + 4])
            if len(selected) == 100:
                return sorted(selected, key=lambda r: rank(r, "order/"))
    raise ValueError("Insufficient groups of four")


def ludb_targets(annotations):
    """Aggregate 500 Hz LUDB wave boundaries in standard lead order. Lead II anchors aligned beats."""
    if len(annotations) != 12:
        raise ValueError("Expected one annotation sequence per lead")
    beats = []
    for ann in annotations:
        beats.append(
            [
                (int(l), int(b), int(r))
                for t, (l, b, r) in enumerate(
                    zip(ann.sample, ann.sample[1:], ann.sample[2:])
                )
                if list(ann.symbol[t : t + 3]) == ["(", "N", ")"]
            ]
        )
    spans, peaks = [], []
    for _, b, _ in beats[1]:
        near = [min(seq, key=lambda v: abs(v[1] - b)) for seq in beats if seq]
        aligned = [r for r in near if abs(r[1] - b) <= 50]
        if len(aligned) >= 8:
            spans.append(2 * (max(c[2] for c in aligned) - min(c[0] for c in aligned)))
            peaks.append(b)
    out = {}
    if spans:
        out["qrs_ms"] = float(np.median(spans))
    if len(peaks) > 1:
        out["fc_bpm"] = float(30000 / np.mean(np.diff(peaks)))
    return out
