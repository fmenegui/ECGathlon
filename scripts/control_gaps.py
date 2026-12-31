"""Organizer-side diagnostics from three complete runs on identical inputs."""
import argparse
import json
from pathlib import Path

from ecgathlon.datasets import Dataset
from ecgathlon.protocolo import VIEWS, write
from ecgathlon.runner import read_submission, validate, plugin
from ecgathlon.scoring import official


def report(data, candidate, constant, agesex):
    gold = data.gold()
    scores = {}
    edges = set()
    for name, folder in zip(("reader", "Constant", "AgeSex"), (candidate, constant, agesex)):
        info = json.loads((folder / "run.json").read_text())
        if info["dataset"] != data.fingerprint or (name != "reader" and info["model"] != name):
            raise ValueError("Wrong input fingerprint or control")
        edges.add(info["edge"])
        rows = read_submission(folder / "predictions.jsonl")
        validate(data, rows)
        scores[name] = official(gold, rows, 0)[0]["placar"]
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
    gains = {}
    for v in [*VIEWS, "indice"]:
        gains[v] = {}
        for event, value in scores["reader"][v].items():
            if value is None:
                continue
            gap = {"score": value[0]}
            for name in ("Constant", "AgeSex"):
                base = scores[name][v][event]
                gap[name] = round(value[0] - base[0], 5) if base else None
            if event in ("IAM", "OMI"):
                gap["above_50"] = round(value[0] - 50, 5)
            gains[v][event] = gap
    return dict(dataset=data.fingerprint, edge=edges.pop(), specificity=specificity,
                gains_pp=gains)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    for key in ("reader", "constant", "agesex", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    write(args.out, report(Dataset(args.dataset), args.reader, args.constant, args.agesex))
