"""Exploratory paired Skill. No inference, ranking, or changes to 1.1."""

import argparse
import json
import math
from collections import defaultdict
from statistics import mean

import numpy as np

from .placar import blocks, index, win
from .protocolo import COR, VIEWS, rows
from .scoring import PATCH, ecg_scores, validate

# Partition existing blocks once. Derived categories are diagnostic only.
MEASUREMENT = [
    (name, [part for part in parts if part[0] == "num"])
    for name, parts in PATCH[:8]
    if any(kind == "num" for kind, _ in parts)
]
INTERPRETATION = [
    (name, [part for part in parts if part[0] in ("recorded", "set") or name == "Ritmo"])
    for name, parts in PATCH[:8]
    if any(kind in ("recorded", "set") for kind, _ in parts) or name == "Ritmo"
]
TRACKS = {"measurement": MEASUREMENT, "interpretation": INTERPRETATION}


def normalized(own, swapped, oracle, oracle_swapped, *, min_gap):
    """Inputs in [0,1]. min_gap is a prespecified fraction, not points."""
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (own, swapped, oracle, oracle_swapped)):
        raise ValueError("Invalid component")
    if not 0 < min_gap <= 1:
        raise ValueError("Choose an oracle gap in (0,1] before scoring")
    gap = oracle - oracle_swapped
    if gap < min_gap:
        raise ValueError("Insufficient oracle separation. No composite score.")
    return 100 * (own - swapped) / gap


def _panel(gold):
    pairs = defaultdict(list)
    people = set()
    coronary = []
    for row in gold:
        person = row.get("patient")
        if not isinstance(person, str) or not person.strip() or person in people:
            raise ValueError("Missing or repeated patient")
        people.add(person)
        if row["tarefa"] == "COR":
            y = row["alvo"]
            if not row.get("bloco") or sorted(y.values()) != [0, 0, 1]:
                raise ValueError("Expected a trio ID and one-hot reference")
            coronary.append(row)
        elif row["tarefa"] == "ECG":
            if not row.get("pair") or type(row.get("age")) is not int or not 0 <= row["age"] <= 120:
                raise ValueError("Missing pair or invalid age")
            if row.get("sex") not in ("F", "M"):
                raise ValueError("Missing recorded sex")
            pairs[row["pair"]].append(row)
        else:
            raise ValueError("Unknown task")
    if not pairs or not coronary:
        raise ValueError("Both ECG pairs and coronary trios are required")
    matched = []
    masked = 0
    for group in pairs.values():
        if len(group) != 2 or len({(r["age"], r["sex"]) for r in group}) != 1:
            raise ValueError("Expected two patients matched on age and sex")
        common = group[0]["alvo"].keys() & group[1]["alvo"].keys()
        if not common:
            raise ValueError("Pair without shared references")
        for row in group:
            masked += len(row["alvo"]) - len(common)
            matched.append(dict(row, alvo={k: row["alvo"][k] for k in common}))
    return matched, blocks(coronary), masked


def _swap(answers):
    return [answers[i ^ 1] for i in range(len(answers))]


def _structured(panel, answers):
    weights = np.ones((1, len(panel)))
    result = {}
    for key, events in TRACKS.items():
        details = {}
        scores = ecg_scores(panel, answers, weights, events, details)
        if any(value is None for value in scores.values()):
            raise ValueError("Unsupported reference block in " + key)
        values = {name: float(score[0]) for name, score in scores.items()}
        result[key] = dict(
            score=mean(values.values()),
            events=values,
            eligible=sum(a["n"] for a in details.values()),
            covered=sum(a["validos"] for a in details.values()),
            support={k: a["n"] for k, a in details.items()},
        )
    return result


def _coronary(trios, lookup, view):
    votes = {"IAM": [], "OMI": []}
    valid = 0
    for trio in trios:
        a, b, c = (lookup[trio[k]["id"], view] for k in COR)
        valid += sum(bool(x) for x in (a, b, c))
        votes["IAM"].append(mean(win(a["sem_iam"], x["sem_iam"]) if a and x else 0 for x in (b, c)))
        votes["OMI"].append(win(c["omi"], b["omi"]) if b and c else 0)
    result = {k: 100 * (2 * mean(v) - 1) for k, v in votes.items()}
    result["coverage"] = valid / (3 * len(trios))
    return result


def evaluate(gold, predictions, *, min_gap):
    """Score a complete frozen submission. Never impute a missing panel or view."""
    validate(gold, predictions)
    lookup = index(predictions, gold)
    panel, trios, masked = _panel(gold)
    targets = [r["alvo"] for r in panel]
    oracle = _structured(panel, targets)
    other = _structured(panel, _swap(targets))
    results = {}
    for view in VIEWS:
        answers = [lookup[r["id"], view] for r in panel]
        own = _structured(panel, answers)
        swapped = _structured(panel, _swap(answers))
        contrasts = {}
        for k in TRACKS:
            scores = [x[k]["score"] for x in (own, swapped, oracle, other)]
            contrasts[k] = dict(
                own=own[k], swapped=swapped[k], oracle=scores[2],
                oracle_swapped=scores[3], gap=scores[2] - scores[3],
                skill=normalized(*scores, min_gap=min_gap),
            )
        cor = _coronary(trios, lookup, view)
        m = contrasts["measurement"]["skill"]
        i = mean([contrasts["interpretation"]["skill"]] * len(INTERPRETATION)
                 + [cor["IAM"], cor["OMI"]])
        results[view] = dict(M=m, I=i, skill=(m + i) / 2, contrasts=contrasts, coronary=cor)
    degraded = [results[v] for v in ("R", "N", "RN")]
    return dict(
        version="skill-v2-draft", eligibility="not_assessed", min_gap=min_gap,
        pairs=len(panel) // 2, trios=len(trios), masked_fields=masked, views=results,
        M=mean(r["M"] for r in results.values()),
        I=mean(r["I"] for r in results.values()),
        skill=mean(r["skill"] for r in results.values()),
        degraded_skill=mean(r["skill"] for r in degraded),
    )


def profile(gold, predictions, *, blank, constant, age_sex, min_gap):
    """Compare frozen submissions on one common roster without copying any IDs."""
    reports = [evaluate(gold, x, min_gap=min_gap)
               for x in (predictions, blank, constant, age_sex)]

    def absolute(report, view, domain):
        data = report["views"][view]
        value = 100 * data["contrasts"][domain]["own"]["score"]
        if domain == "measurement":
            return value
        cor = data["coronary"]
        return mean([value] * len(INTERPRETATION) +
                    [(cor[k] + 100) / 2 for k in ("IAM", "OMI")])

    gains = {}
    for view in VIEWS:
        gains[view] = {}
        for domain in TRACKS:
            own, *blind = [absolute(r, view, domain) for r in reports]
            gains[view][domain] = own - max(blind)
    return dict(
        gain_points=gains,
        robustness=mean(mean(gains[v].values()) for v in ("R", "N", "RN")),
    )


GATES = frozenset(("blank", "constant", "age_sex", "skill", "counterfactual"))


def holm_gates(roster, tests, *, alpha=0.05):
    """Combine valid, externally supplied one-sided p-values. Missing models fail."""
    roster = list(roster)
    if not 0 < alpha < 1 or not roster or len(set(roster)) != len(roster):
        raise ValueError("Invalid alpha or model family")
    if set(tests) - set(roster):
        raise ValueError("Unknown model")
    joint = {}
    for name in roster:
        values = tests.get(name, {})
        if set(values) - GATES or any(
            type(p) not in (float, int) or not 0 <= p <= 1 for p in values.values()
        ):
            raise ValueError("Invalid gate or p-value")
        joint[name] = max(values.get(k, 1.0) for k in GATES)
    result = {}
    adjusted = 0.0
    for i, name in enumerate(sorted(roster, key=joint.get)):
        adjusted = max(adjusted, min(1.0, (len(roster) - i) * joint[name]))
        result[name] = dict(joint_p=joint[name], holm_p=adjusted, passed=adjusted <= alpha)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold")
    parser.add_argument("predictions")
    parser.add_argument("--min-gap", type=float, required=True)
    args = parser.parse_args()
    report = evaluate(rows(args.gold), rows(args.predictions), min_gap=args.min_gap)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
