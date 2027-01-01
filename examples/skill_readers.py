"""Synthetic score stress tests. Run python -m examples.skill_readers."""

import argparse
import random
from statistics import mean, stdev

from ecgathlon.placar import oracle
from ecgathlon.protocolo import AXES, CATS, COR, SETS, TIMES, TOL
from ecgathlon.skill_v2 import evaluate


def fixture(n=20):
    """Two contrasting templates per pair and one coronary trio per pair."""
    gold = []
    for j in range(n):
        for i in range(2):
            uid = f"e{j}_{i}"
            y = {k: t * (4 + i * 4) if k in TIMES else t * (4 * i - 2)
                 for k, t in TOL.items()}
            y.update({k: [labels[i]] for k, labels in SETS.items()})
            y.update(ritmo=CATS["ritmo"][i], sinusal=CATS["sinusal"][i])
            gold.append(dict(id=uid, patient=uid, tarefa="ECG", pair=f"p{j}",
                             age=40 + j, sex="F", alvo=y))
        for k in COR:
            uid = f"c{j}_{k}"
            gold.append(dict(id=uid, patient=uid, tarefa="COR", bloco=f"t{j}",
                             alvo={a: int(k == a) for a in COR}))
    return gold


def submission(gold, mode, seed=44):
    rng = random.Random(seed)
    rows = oracle(gold)
    for row in rows:
        y = row["resposta"]
        ecg = "fc_bpm" in y
        fallback = gold[0]["alvo"] if ecg else {k: 1 / 3 for k in COR}
        if mode == "perfect":
            continue
        if mode == "five_percent" and row["id"].startswith(("e0_", "c0_")):
            continue
        if mode == "random":
            row["resposta"] = rng.choice(gold[:2] if ecg else gold[2:5])["alvo"]
        elif mode == "two_sigma":
            if ecg:
                out = dict(y)
                for k, t in TOL.items():
                    z = rng.gauss(y[k], 2 * t)
                    out[k] = (z + 180) % 360 - 180 if k in AXES else z
                row["resposta"] = out
        elif mode == "rate" and ecg:
            row["resposta"] = dict(fallback, fc_bpm=y["fc_bpm"])
        elif mode in ("rate", "constant", "five_percent"):
            row["resposta"] = fallback
        elif mode == "blank":
            row["resposta"] = {}
        else:
            raise ValueError(mode)
    return rows


def score(gold, mode, seed=44):
    return evaluate(gold, submission(gold, mode, seed), min_gap=0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=100)
    n = parser.parse_args().draws
    if n < 2:
        parser.error("At least two draws required")
    gold = fixture()
    print("Synthetic stress test. No clinical data. No eligibility decision.")
    print("reader,M,I,skill")
    for mode in ("perfect", "constant", "random", "five_percent", "rate", "two_sigma", "blank"):
        result = score(gold, mode)
        print(mode, *(round(result[k], 3) for k in ("M", "I", "skill")), sep=",")
    draws = [score(gold, "random", seed=i)["skill"] for i in range(n)]
    print(f"Random reader over {n} seeds: mean={mean(draws):.3f}, SD={stdev(draws):.3f}, "
          f"positive={sum(x > 0 for x in draws)}/{n}")


if __name__ == "__main__":
    main()
