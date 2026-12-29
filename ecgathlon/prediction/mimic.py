"""Coorte auxiliar de FA documentada. Executar somente no ambiente autorizado."""

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

SIN = re.compile(
    r"^(?:(?:normal|marked|borderline|slow|rapid) +)?sinus +(rhythm|bradycardia|tachycardia|arrhythmia)\b",
    re.I,
)
AF = re.compile(r"^(?:coarse +|fine +)?(?:atrial +fibrillation|a[ -]?fib)\b", re.I)
ANY = re.compile(r"atrial +(?:fib|flutt)|\b(?:a[- ]?fib|a[- ]?flut|afib|afl)\b", re.I)
UNSURE = re.compile(
    r"(?i)flutt|[?]|possible|probable|cannot|consider|compar|replac|resolved|history|no longer|suspect|versus|\bvs\b|rule out"
)
ICD = re.compile(r"(?<![A-Z0-9])I48", re.I)


def flag(lines):
    top = lines[0].strip()
    alltext = " ".join(x for x in lines if x)
    anyaf = bool(ANY.search(alltext))
    sinus = bool(SIN.match(top) and not UNSURE.search(top) and not anyaf)
    af = bool(AF.match(top) and not UNSURE.search(top))
    return sinus, af, anyaf, bool(top)


def day(s):
    return date.fromisoformat(s[:10]).toordinal()


def fold(s):
    return (
        int.from_bytes(hashlib.sha256(("ECA-FU-1/" + s).encode()).digest()[:4], "big")
        % 5
    )


def readzip(f, nm):
    with f.open(nm) as stream:
        yield from csv.reader(
            io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
        )


def build(base, archive):
    with open(base, encoding="utf-8-sig") as f:
        r = list(csv.DictReader(f))
    assert (
        len({x["subject_id"] for x in r})
        == len(r)
        == len({x["baseline_study_id"] for x in r})
    )
    dic = {
        x["subject_id"]: x
        for x in r
        if 18 <= float(x["age"]) <= 89
        and x["gender"] in ("M", "F")
        and x["af_ecg"] == "False"
        and x["sinus_statement"] == "True"
    }
    all_index = {x["baseline_study_id"]: x["subject_id"] for x in r}
    first = {}
    index_conflicts = 0
    index_matches = 0
    ix = {k: day(x["baseline_time"]) for k, x in dic.items()}
    hist = defaultdict(list)
    dates = {}
    conflict = set()
    seen = set()
    with zipfile.ZipFile(archive) as z:
        rows = readzip(z, "machine_measurements.csv")
        h = next(rows)
        assert h[:4] == ["subject_id", "study_id", "cart_id", "ecg_time"]
        assert h[4:22] == ["report_" + str(i) for i in range(18)]
        for row in rows:
            if row[1] in all_index and all_index[row[1]] == row[0]:
                first[row[1]] = day(row[3])
            if row[0] in dic:
                t = day(row[3]) - ix[row[0]]
                assert row[1] not in dates
                dates[row[1]] = (row[0], t)
                if t <= 730:
                    hist[row[0]].append((row[1], t, *flag(row[4:22])))
        rows = readzip(z, "records_w_diag_icd10.csv")
        h = next(rows)
        fields = [
            h.index(k)
            for k in ["subject_id", "study_id", "ecg_time", "all_diag_all", "file_name"]
        ]
        for row in rows:
            k = row[fields[0]]
            sid = row[fields[1]]
            if sid in first and all_index[sid] == k:
                index_matches += 1
                index_conflicts += int(first[sid] != day(row[fields[2]]))
            if k not in dic:
                continue
            a = dic[k]
            t = day(row[fields[2]]) - ix[k]
            sid = row[fields[1]]
            if sid not in dates or dates[sid] != (k, t) or sid in seen:
                conflict.add(k)
            seen.add(sid)
            if sid == a["baseline_study_id"]:
                a["wfdb"] = row[fields[4]]
            if t <= 365 and ICD.search(row[fields[3]]):
                a["i48_before" if t <= 0 else "i48_after"] = True
    conflict.update(dates[sid][0] for sid in dates.keys() - seen)
    counts = Counter(
        original=len(r),
        index_matches=index_matches,
        index_date_conflicts=index_conflicts,
        adult_metadata=len(dic),
        time_conflict=len(conflict),
    )
    eligible = []
    for k, a in dic.items():
        if k in conflict:
            continue
        H = hist[k]
        if (
            not a.get("wfdb")
            or sum(
                1
                for i, t, s, f, anyaf, ok in H
                if i == a["baseline_study_id"] and t == 0 and s
            )
            != 1
        ):
            continue
        counts["index_verified"] += 1
        if a.get("i48_before") or any(anyaf and t <= 0 for i, t, s, f, anyaf, ok in H):
            continue
        if a.get("first_any_af_time") and day(a["first_any_af_time"]) <= ix[k]:
            continue
        counts["index_clean"] += 1
        died = day(a["dod"]) - ix[k] if a["dod"] else 999999
        year = [q for q in H if 1 <= q[1] <= 365]
        confirmed = any(q[3] for q in year)
        control = (
            any(q[2] for q in year)
            and not any(q[4] for q in year)
            and not a.get("i48_after")
        )
        if not (confirmed or control):
            continue
        counts["labeled_first_year"] += 1
        counts["positive_first_year"] += int(confirmed)
        # Follow-up after 365 in BOTH groups. Avoid treating absence of tests as absence of AF.
        if died <= 365 or not any(
            366 <= t <= min(730, died) and ok for i, t, s, f, anyaf, ok in H
        ):
            continue
        counts["paired_window"] += 1
        counts["event"] += int(confirmed)
        counts["heldout"] += int(fold(k) == 0)
        counts["event_heldout"] += int(confirmed and fold(k) == 0)
        counts["prior_year_observed"] += int(
            any(-730 <= q[1] <= -365 and q[5] for q in H)
        )
        a.update(target=int(confirmed), fold=fold(k))
        eligible.append(a)
    return eligible, dict(counts)


def features(a):
    # Only measurements from baseline, no reports, codes or future data.
    def val(k):
        try:
            return float(a[k])
        except (ValueError, TypeError):
            return float("nan")

    return [
        val("age"),
        int(a["gender"] == "F"),
        val("heart_rate"),
        val("p_duration_ms"),
        val("qrs_duration_ms"),
        val("qrs_onset") - val("p_onset"),
        val("p_axis"),
        val("qrs_axis"),
        val("t_axis"),
    ]


def controls(rows):
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.array([features(a) for a in rows], float)
    for j, (lo, hi) in enumerate(
        [
            (18, 89),
            (0, 1),
            (20, 260),
            (35, 250),
            (35, 250),
            (50, 500),
            (-180, 180),
            (-180, 180),
            (-180, 180),
        ]
    ):
        X[(X[:, j] < lo) | (X[:, j] > hi), j] = np.nan
    test = np.array([a["fold"] == 0 for a in rows])
    y = np.array([a["target"] for a in rows])
    out = {}
    preds = {}
    for label, cols in [
        ("age_sex", slice(0, 2)),
        ("ecg_only", slice(2, None)),
        ("combined", slice(None)),
    ]:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=500),
        )
        model.fit(X[~test, cols], y[~test])
        p = model.predict_proba(X[test, cols])[:, 1]
        preds[label] = p
        out[label] = dict(
            auroc=roc_auc_score(y[test], p),
            ap=average_precision_score(y[test], p),
            brier=brier_score_loss(y[test], p),
        )
    from .metrics import ci_auc

    for label in out:
        out[label]["ci_auc"] = ci_auc(y[test], preds[label], 1000)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument(
        "--private",
        type=Path,
        help="Gera chave e caminhos SOMENTE no ambiente autorizado.",
    )
    args = p.parse_args()
    rows, summary = build(args.base, args.archive)
    if args.private:
        import os

        os.umask(0o077)
        with args.private.open("x") as f:
            for a in rows:
                if a["fold"] == 0:
                    f.write(
                        json.dumps(
                            {
                                k: a[k]
                                for k in [
                                    "wfdb",
                                    "target",
                                    "age",
                                    "gender",
                                    "baseline_study_id",
                                ]
                            }
                        )
                        + "\n"
                    )
    print(json.dumps(dict(flow=summary, controls=controls(rows)), indent=2))
