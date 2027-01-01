"""ecgathlon [demo | run | score | compare | check | export | schema]"""

import argparse
import json
from pathlib import Path

from . import __version__
from .datasets import Dataset
from .protocolo import CATS, COR, EVENTS, SETS, TOL, VIEWS
from .runner import read_submission, run, score, validate


def sanity(q):
    """Intentional non-image baseline for the installation check only."""
    if q.task == "COR":
        return dict(sem_iam=1 / 3, iam_sem_omi=1 / 3, omi=1 / 3)
    return {"fc_bpm": 70, "ritmo": "SINUSAL", "cinc": ["NORM"]}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ecgathlon",
        description="Fixed ECG pages with age and sex. Start with ecgathlon demo.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="action", required=True)
    viewer = commands.add_parser(
        "report", help="Create an offline comparison page from saved scores"
    )
    viewer.add_argument(
        "readers", nargs="+", help="Each entry has the form LABEL=DIRECTORY"
    )
    viewer.add_argument("--out", type=Path, default=Path("comparison.html"))
    for name, help_ in [
        ("demo", "16 offline smoke tests using a constant reader"),
        ("run", "Evaluate a vision model, resume if interrupted"),
        ("score", "Score saved answers, optionally add a metric"),
        ("compare", "Compare two saved runs, paired by exam and matched trio"),
        ("check", "Validate without reading a reference"),
        ("export", "Create an image-only input bundle without keys"),
        ("schema", "Show task instructions, units, categories and grammar"),
    ]:
        p = commands.add_parser(name, help=help_)
        if name == "schema":
            p.add_argument(
                "--form", choices=["positional", "named", "named-v2"], default="positional"
            )
        if name == "compare":
            p.add_argument("first", type=Path, help="Candidate predictions.jsonl")
            p.add_argument("second", type=Path, help="Reference predictions.jsonl")
            p.add_argument("--bootstrap", type=int, default=2000)
        if name != "schema":
            if name != "demo":
                p.add_argument(
                    "--dataset",
                    default="smoke",
                    help="synthetic smoke, external dataset, or organizer folder",
                )
            if name not in ["check"]:
                p.add_argument("--out", default="ecg-" + name, type=Path)
        if name in ["run", "score", "demo"]:
            p.add_argument(
                "--metric",
                action="append",
                default=[],
                help="Trusted local file with compute(records), repeatable",
            )
            p.add_argument("--bootstrap", type=int, default=2000)
        if name in ["check", "score"]:
            p.add_argument("predictions", type=Path)
        if name == "run":
            p.add_argument(
                "--model",
                required=True,
                help="Served model id, or display name for your adapter",
            )
            p.add_argument(
                "--revision",
                default="unspecified",
                help="Immutable checkpoint or snapshot id",
            )
            p.add_argument(
                "--track",
                choices=["direct", "calculator", "coding", "tools", "supervised", "control"],
                default="direct",
                help="Vision Only (direct), Vision + Calculator or Vision + Coding. Other labels are legacy or controls.",
            )
            p.add_argument(
                "--form",
                choices=["positional", "named", "named-v2", "both"],
                default="positional",
                help="Keep separate runs for each output format",
            )
            g = p.add_mutually_exclusive_group()
            g.add_argument(
                "--endpoint",
                default="http://127.0.0.1:8000/v1",
                help="Local OpenAI-compatible chat endpoint",
            )
            g.add_argument(
                "--adapter",
                type=Path,
                help="Trusted Python file defining predict(request)",
            )
            p.add_argument(
                "--mode",
                choices=["chat", "llama.cpp"],
                default="chat",
                help="llama.cpp adds a grammar and a seed",
            )
            p.add_argument("--workers", type=int, default=1)
            p.add_argument(
                "--edge",
                type=int,
                choices=[0, 512, 1024, 2048],
                default=None,
                help="Maximum image edge. Default native (0) for named-v2, 512 otherwise. Never pool different settings.",
            )
            p.add_argument(
                "--blind", action="store_true", help="Never open a reference file"
            )
    args = parser.parse_args(argv)
    name = args.action
    if name == "report":
        from .reports import report

        report(args.readers, args.out)
        return
    if name == "schema":
        from . import named, protocol, strict

        spec = {"positional": protocol, "named": named, "named-v2": strict}[args.form]
        print(
            json.dumps(
                dict(
                    events=EVENTS,
                    weights=VIEWS,
                    numeric_tolerances=TOL,
                    categories=CATS,
                    lists=SETS,
                    coronary=COR,
                    units="bpm, ms, degrees, mV. Compact amplitude values are in 0.01 mV.",
                    form=args.form,
                    max_tokens=strict.LIMITS if spec is strict else {"COR": 24, "ECG": 650},
                    structured_prompt=spec.PROMPT,
                    coronary_prompt=spec.CARD,
                    structured_grammar=spec.grammar(False),
                    coronary_grammar=spec.grammar(True),
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if name == "run":
        run_suite(args)
        return
    data = Dataset(
        "smoke" if name == "demo" else args.dataset,
        form=getattr(args, "form", "positional"),
    )
    if name == "compare":
        from .paired import compare

        compare(
            data,
            read_submission(args.first),
            read_submission(args.second),
            args.out,
            args.bootstrap,
        )
        return
    if name == "export":
        data.export(args.out)
        return
    if name in ["score", "check"]:
        pred = read_submission(args.predictions)
        validate(data, pred)
        if name == "check":
            print(f"OK. {len(pred)} unique predictions including explicit abstentions.")
            return
    if name == "demo":
        pred = run(
            data,
            args.out,
            model="constant-demo",
            predict=sanity,
            revision=__version__,
            track="control",
        )
    score(data, pred, args.out, metrics=args.metric, bootstrap=args.bootstrap)


def run_suite(args):
    import zipfile

    from .paired import compare
    from .reports import page

    if args.track in ("calculator", "coding") and not args.adapter:
        raise ValueError("Tool tracks require a trusted --adapter")
    forms = ["positional", "named"] if args.form == "both" else [args.form]
    results = {}
    predictions = {}
    reference = None
    for form in forms:
        out = args.out / form if len(forms) > 1 else args.out
        data = Dataset(args.dataset, form=form)
        if reference is not None and data.fingerprint != reference:
            raise ValueError("Dataset has changed between formats")
        reference = data.fingerprint
        pred = run(
            data,
            out,
            model=args.model,
            endpoint=args.endpoint,
            adapter=args.adapter,
            mode=args.mode,
            workers=args.workers,
            edge=args.edge,
            revision=args.revision,
            track=args.track,
        )
        if args.blind or not data.has_key():
            path = out / "submission.zip"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for name in ["predictions.jsonl", "run.json"] + (
                    ["format_audit.json"] if form == "named-v2" else []
                ):
                    z.write(out / name, name)
            print(f"Blind run. Send only {path} for organizer scoring.")
        else:
            predictions[form] = pred
            results[form] = score(
                data, pred, out, metrics=args.metric, bootstrap=args.bootstrap
            )
    if len(forms) > 1:

        def inputs(form):
            return {
                (r["id"], r["vista"]): r["sha256"]
                for r in read_submission(args.out / form / "raw.jsonl")
            }

        if inputs("positional") != inputs("named"):
            raise ValueError("The two runs used different images.")
        if results:
            compare(
                data,
                predictions["named"],
                predictions["positional"],
                args.out,
                args.bootstrap,
            )
            page(results, args.out / "comparison.html")
