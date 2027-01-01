"""Run matched synthetic simulations without inference or model downloads."""

import argparse
import csv
import sys
from copy import deepcopy
from statistics import mean, stdev

from ecgathlon import paired_accuracy, skill_v2
from ecgathlon.placar import oracle
from ecgathlon.protocolo import TOL
from examples.skill_readers import fixture, submission

MODES = ("perfect", "constant", "random", "five_percent", "rate", "two_sigma", "blank")
METRICS = ("skill", "accuracy", "contrast")


def inflation(shift=.75):
    gold = fixture(1)
    for i in range(2):
        for k, tol in TOL.items():
            gold[i]["alvo"][k] = (3 + i * .25) * tol
    answers = deepcopy(oracle(gold))
    for r in answers:
        if r["id"].startswith("e"):
            sign = 1 if r["id"] == "e0_1" else -1
            r["resposta"] = dict(r["resposta"])
            for k, tol in TOL.items():
                r["resposta"][k] += sign * shift * tol
    return gold, answers


def compare(gold, answers, *, include_screen=False):
    a = skill_v2.evaluate(gold, answers, min_gap=.01)
    b = paired_accuracy.evaluate(gold, answers, min_gap=.01)
    scores = a["skill"], b["accuracy"], b["contrast"]
    if include_screen:
        return (*scores, b["nonrate_screen"]["p_bound"])
    return scores


def simulate(n):
    gold = fixture()
    for mode in MODES:
        yield (mode, 44, *compare(gold, submission(gold, mode, seed=44), include_screen=True))
    yield ("inflation", "", *compare(*inflation(), include_screen=True))
    for i in range(n):
        yield ("random_sweep", i, *compare(gold, submission(gold, "random", seed=i), include_screen=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=200)
    n = parser.parse_args().draws
    if n < 2:
        parser.error("At least two draws required")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("reader", "seed", *METRICS, "nonrate_p_bound"))
    data = []
    for row in simulate(n):
        writer.writerow(row)
        if row[0] == "random_sweep":
            data.append(row[2:])
    for k, v in zip(METRICS, zip(*data)):
        print(f"{k}: mean={mean(v):.5f}, SD={stdev(v):.5f}, positive={sum(x>0 for x in v)}/{n}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
