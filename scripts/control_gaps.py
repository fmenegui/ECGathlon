"""Organizer-side diagnostics from three complete runs on identical inputs."""
import argparse
import json
from pathlib import Path

from ecgathlon.placar import qi
from ecgathlon.datasets import Dataset
from ecgathlon.protocolo import VIEWS, write
from ecgathlon.runner import read_submission, validate, plugin
from ecgathlon.scoring import official


def report(data, candidate, constant, agesex, bootstrap=2000):
    if not 0 <= bootstrap <= 10000:
        raise ValueError("Use 0 to 10000 draws")
    gold = data.gold()
    scores = {}
    draws = {}
    edges = set()
    for name, folder in zip(("reader", "Constant", "AgeSex"), (candidate, constant, agesex)):
        info = json.loads((folder / "run.json").read_text())
        if info["dataset"] != data.fingerprint or (name != "reader" and info["model"] != name):
            raise ValueError("Wrong input fingerprint or control")
        edges.add(info["edge"])
        rows = read_submission(folder / "predictions.jsonl")
        validate(data, rows)
        draws[name] = {}
        scores[name] = official(gold, rows, bootstrap, collect=draws[name])[0]["placar"]
        if name == "reader":
            by = {(r["id"], r["vista"]): r["resposta"] for r in rows}
    if len(edges) != 1:
        raise ValueError("Use matched resolutions")
    items = {a["id"]: a for a in data.items}
    swap = plugin(Path(__file__).resolve().parents[1] / "examples/swap.py", "compute")
    specificity = {}
    for v in VIEWS:
        specificity[v] = swap([dict(task=g["tarefa"], reference=g["alvo"],
                                    prediction=by[g["id"], v], age=items[g["id"]]["age"],
                                    sex=items[g["id"]]["sex"]) for g in gold])
    oracle = swap([dict(task=g["tarefa"], reference=g["alvo"], prediction=g["alvo"],
                        age=items[g["id"]]["age"], sex=items[g["id"]]["sex"]) for g in gold])
    gains = {}
    for v in [*VIEWS, "indice"]:
        gains[v] = {}
        for event, value in scores["reader"][v].items():
            if value is None:
                continue
            gap = {"score": value[0], "intervals95": {}}
            candidate_draws = draws["reader"][v][event]
            for name in ("Constant", "AgeSex"):
                base = draws[name][v][event]
                diff = qi(candidate_draws - base) if base is not None else None
                gap[name] = diff[0] if diff else None
                gap["intervals95"][name] = diff[1:] if diff and bootstrap else None
            if event in ("IAM", "OMI"):
                diff = qi(candidate_draws - .5)
                gap["above_50"] = diff[0]
                gap["intervals95"]["above_50"] = diff[1:] if bootstrap else None
            gains[v][event] = gap
    return dict(dataset=data.fingerprint, edge=edges.pop(), specificity=specificity,
                gains_pp=gains, oracle_specificity=oracle, primary="mean_no_rate",
                bootstrap=bootstrap, seed=1024)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    for key in ("reader", "constant", "agesex", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    write(args.out, report(Dataset(args.dataset), args.reader, args.constant, args.agesex, args.bootstrap))
