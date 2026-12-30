"""Separate blind inference from organizer-only scoring."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import __version__
from ..datasets import digest, resolve
from ..protocolo import lines, write
from ..runner import read_submission
from ..synthetic import signal
from . import reader
from .evaluation import NBOOT, NPERM, SEED, decode, evaluate
from .panels import check_splits, optical, panels, prepare


def run(
    directory,
    out,
    *,
    port=None,
    model=None,
    revision=None,
    seed=SEED,
    vision_only=False,
):
    if port is not None and not (model and revision):
        raise ValueError("Declare a served model and immutable revision")
    dst = Path(out)
    dst.mkdir(parents=True, exist_ok=False)
    root = Path(directory).resolve()
    metadata = dict(
        sdk=__version__,
        protocol="C4-dev",
        direct_only=vision_only,
        mode="optical" if port is None else "llama.cpp",
        model=model,
        revision=revision,
        seed=seed,
        manifest_sha256=digest(resolve(root, "manifest.json").read_bytes()),
    )
    write(dst / "run.json", metadata)
    request = (
        reader.local_reader(port, model, seed, cache=not vision_only)
        if port is not None
        else None
    )
    path = dst / "predictions.partial"
    n = 0
    with path.open("x") as f:
        for case, blobs in panels(directory):
            result = (
                dict(vision=reader.direct(request, blobs))
                if request and vision_only
                else reader.do_case(request, blobs)
                if request
                else dict(values=optical(blobs))
            )
            print(
                json.dumps(dict(case=case, **result), allow_nan=False),
                file=f,
                flush=True,
            )
            n += 1
    if not n:
        raise ValueError("No images to evaluate")
    path.rename(dst / "predictions.jsonl")
    return n


def demo():
    """Exercise blind transport and the real optical reader. Toy targets are arbitrary."""
    with TemporaryDirectory() as td:
        root = Path(td)
        rows = []
        for i in range(8):
            rate = 54 + 6 * i
            name = f"pulse{i}.npz"
            np.savez(root / name, signal=signal(rate, 0.8 + i * 0.04))
            rows.append(
                dict(
                    case=f"toy{i}",
                    patient=f"p{i}",
                    signal=name,
                    codes=["toy"],
                    reference=[rate, 90 + i, 410 - i * 6, 0],
                    site="synthetic",
                    layout="fixed",
                )
            )
        lines(root / "roster.jsonl", rows)
        prepare(root / "roster.jsonl", root / "panel")
        run(root / "panel/blind", root / "run")
        refs = json.loads((root / "panel/private/reference.json").read_text())
        z = decode(refs, read_submission(root / "run/predictions.jsonl"), "values")
        return dict(synthetic=True, **evaluate(refs, z, bootstrap=0, permutations=0))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ecgathlon-c4", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Offline synthetic pipeline check")
    p = sub.add_parser("audit", help="Check for repeated patients, cases and signals")
    p.add_argument("rosters", type=Path, nargs="+")
    p = sub.add_parser(
        "prepare", help="Organizer only. Render external records to four blind PNGs"
    )
    p.add_argument("roster", type=Path)
    p.add_argument("--exclude", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    for cmd in ("optical", "run"):
        p = sub.add_parser(
            cmd,
            help="Fixed pixel reader"
            if cmd == "optical"
            else "Local llama.cpp vision and tool tracks",
        )
        p.add_argument("blind", type=Path)
        p.add_argument("--out", type=Path, required=True)
        if cmd == "run":
            p.add_argument(
                "--vision-only",
                action="store_true",
                help="One vision call. No tool or prompt caching",
            )
            p.add_argument("--port", type=int, default=8800)
            p.add_argument("--model", required=True)
            p.add_argument("--revision", required=True)
            p.add_argument("--seed", type=int, default=SEED)
    p = sub.add_parser("score", help="Organizer only. Score one frozen track")
    p.add_argument("references", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--track", choices=("vision", "agent", "values"), required=True)
    p.add_argument(
        "--design", choices=("development", "disjoint"), default="development"
    )
    p.add_argument("--bootstrap", type=int, default=NBOOT)
    p.add_argument("--permutations", type=int, default=NPERM)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--curves", action="store_true")
    p.add_argument("--out", type=Path)
    a = parser.parse_args(argv)
    if a.command == "audit":
        print(check_splits(*a.rosters), "unique patients")
    elif a.command == "prepare":
        print(prepare(a.roster, a.out, a.exclude), "cases prepared")
    elif a.command in ("optical", "run"):
        kwargs = (
            {
                k: getattr(a, k)
                for k in ("model", "revision", "port", "seed", "vision_only")
            }
            if a.command == "run"
            else {}
        )
        print(run(a.blind, a.out, **kwargs), "predictions saved")
    elif a.command == "demo":
        print(json.dumps(demo(), indent=2, allow_nan=False))
    else:
        refs = json.loads(a.references.read_text())
        z = decode(refs, read_submission(a.predictions), a.track)
        result = evaluate(
            refs,
            z,
            design=a.design,
            bootstrap=a.bootstrap,
            permutations=a.permutations,
            seed=a.seed,
            curves=a.curves,
        )
        result.update(
            track=a.track,
            sdk=__version__,
            submission_sha256=digest(a.predictions.read_bytes()),
            reference_sha256=digest(a.references.read_bytes()),
        )
        s = json.dumps(result, indent=2, allow_nan=False)
        if a.out:
            with a.out.open("x") as f:
                print(s, file=f)
        else:
            print(s)


if __name__ == "__main__":
    main()
