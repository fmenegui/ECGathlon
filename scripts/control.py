"""Fit a structured control and save predictions for a separate blind dataset."""

import argparse
from pathlib import Path

from ecgathlon.controls import SYSTEMS, build
from ecgathlon.datasets import Dataset
from ecgathlon.runner import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training")
    p.add_argument("blind")
    p.add_argument("--model", choices=list(SYSTEMS), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=512)
    p.add_argument("--train-edge", type=int, default=0)
    p.add_argument("--edge", type=int, default=0, choices=(0, 512, 1024, 2048))
    args = p.parse_args()
    train, blind = Dataset(args.training), Dataset(args.blind)
    if any(
        {a[k] for a in train.items} & {a[k] for a in blind.items}
        for k in ("id", "sha256")
    ):
        raise ValueError("Train and evaluation overlap")
    predict = build(train, args.model, seed=args.seed, edge=args.train_edge)
    run(
        blind,
        args.out,
        model=args.model,
        revision=f"{train.fingerprint}-{args.seed}-{args.train_edge}",
        track="supervised" if args.model not in ("Constant", "AgeSex") else "control",
        edge=args.edge,
        predict=predict,
    )


if __name__ == "__main__":
    main()
