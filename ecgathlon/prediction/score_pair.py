"""Matched-pair choice. Report coverage and exact interval without assuming independence within pair."""

import argparse
import json

from scipy.stats import binomtest

from .score import index, validate


def evaluate_pair(key, answer):
    if set(key) != set(answer):
        raise ValueError("Mismatched sets")
    wins = n = chosen_a = count_a = 0
    brier = []
    for k, v in answer.items():
        validate({i: j for i, j in v.items() if i != "id"}, ["p_A"])
        p = v["p_A"]
        actual = key[k]["target"]
        count_a += actual
        if p is None:
            continue
        brier.append((p - actual) ** 2)
        if p == 0.5:
            continue
        n += 1
        chosen_a += int(p > 0.5)
        wins += int((p > 0.5) == actual)
    d = dict(
        total_pairs=len(key),
        target_a=count_a,
        chosen_a=chosen_a,
        decisions=n,
        correct=wins,
        ties_or_abstention=len(key) - n,
        coverage=n / len(key),
        brier=sum(brier) / len(brier) if brier else None,
    )
    if n:
        test = binomtest(wins, n, p=0.5, alternative="two-sided")
        d.update(
            accuracy=wins / n,
            exact_ci95=list(test.proportion_ci(0.95, method="exact")),
            p_two_sided=test.pvalue,
        )
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("answers")
    args = ap.parse_args()
    print(json.dumps(evaluate_pair(index(args.key), index(args.answers)), indent=2))
