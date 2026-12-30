"""Controlled direct-vision run. Keep organizer and reader in separate environments."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import requests

from ..datasets import digest
from ..runner import read_submission
from . import panels, reader
from .analysis import analyze
from .evaluation import decode, parse
from .lock import (
    build,
    hashed,
    hashfile,
    load_plan,
    need,
    read,
    ready,
    template,
    utc,
    validated,
)


def collect(images, req):
    attempts = []
    for attempt in range(2):
        started = utc()
        start = time.monotonic()
        try:
            result = reader.direct(req, images)
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as e:
            attempts.append(
                dict(
                    start=started,
                    seconds=time.monotonic() - start,
                    status=type(e).__name__,
                )
            )
            if attempt == 0:
                continue
            result = dict(text="", stop="transport_loss")
            return result, attempts, True
        attempts.append(
            dict(start=started, seconds=time.monotonic() - start, status="received")
        )
        return result, attempts, False


def dry_request(messages, grammar, limit):
    need(
        len(messages) == 1
        and len(messages[0]["content"]) == 6
        and grammar == reader.GRAM
        and limit == 58,
        "Direct request contract",
    )
    return dict(
        text=json.dumps(dict.fromkeys(("hr_bpm", "qrs_ms", "qt_ms", "axis_deg"))),
        stop="stop",
    )


def execute(blind, planfile, anchor, out, *, port=None, binaries=None):
    plan = load_plan(planfile, anchor)
    cfg = plan["config"]
    dry = cfg["mode"] == "dry"
    out = Path(out)
    need(
        not out.resolve().is_relative_to(Path(blind).resolve()),
        "Write outside blind inputs",
    )
    manifest = validated(blind, plan["manifest"])
    need(len(manifest) == plan["n"], "Unexpected sample size")
    if dry:
        need(port is None and not binaries, "No endpoint in dry mode")
        request = dry_request
    else:
        for name in ("weights", "projector", "engine", "template"):
            need(
                binaries
                and binaries.get(name)
                and hashfile(binaries[name]) == cfg[name + "_sha256"],
                "Check local " + name,
            )
        request = reader.local_reader(port, cfg["model"], cache=False, audited=True)
    # Fail before the first call if a later panel is corrupted.
    need(sum(1 for _ in panels.panels(blind)) == len(manifest), "Preflight failed")
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    start = utc()
    path = out / "incomplete.jsonl"
    with path.open("x", encoding="utf-8") as f:
        for m, (case, images) in zip(manifest, panels.panels(blind), strict=True):
            need(
                m["case"] == case and [digest(b) for b in images] == m["png_sha256"],
                "Panel changed",
            )
            v, attempts, loss = collect(images, request)
            if not dry and v.get("served") is not None:
                need(
                    v["served"] == cfg["model"],
                    "Served model differs from frozen alias",
                )
            item = dict(
                case=case,
                request_sha256=hashed([anchor, m]),
                vision=v,
                attempts=attempts,
                loss=loss,
            )
            print(json.dumps(item, allow_nan=False), file=f, flush=True)
            os.fsync(f.fileno())
    need(hashfile(Path(blind) / "manifest.json") == plan["manifest"], "Inputs changed")
    path.rename(out / "answers.jsonl")
    seal = dict(
        started=start,
        ended=utc(),
        plan=anchor,
        answers=hashfile(out / "answers.jsonl"),
        n=len(manifest),
        mode=cfg["mode"],
        arm=plan["arm"],
    )
    with (out / "seal.json").open("x") as f:
        print(json.dumps(seal, sort_keys=True), file=f)
    return hashfile(out / "seal.json")


def check_answers(folder, manifest, anchor, seal_hash, plan):
    folder = Path(folder)
    need(hashfile(folder / "seal.json") == seal_hash, "Unexpected completion seal")
    seal = read(folder / "seal.json")
    need(
        seal["plan"] == anchor
        and seal["answers"] == hashfile(folder / "answers.jsonl")
        and seal["mode"] == plan["config"]["mode"]
        and seal["arm"] == plan["arm"],
        "Run does not match its commitment",
    )
    rows = read_submission(folder / "answers.jsonl")
    need(len(rows) == seal["n"] == len(manifest) == plan["n"], "Incomplete run")
    for r, m in zip(rows, manifest):
        need(
            set(r) == {"case", "request_sha256", "vision", "attempts", "loss"}
            and r["case"] == m["case"]
            and r["request_sha256"] == hashed([anchor, m]),
            "Unexpected track, order or request",
        )
        need(type(r["loss"]) is bool and len(r["attempts"]) in (1, 2), "Retry count")
        status = [a["status"] for a in r["attempts"]]
        need(
            all(
                s
                in (
                    "ConnectionError",
                    "ConnectTimeout",
                    "ReadTimeout",
                    "Timeout",
                    "ChunkedEncodingError",
                    "ProxyError",
                    "SSLError",
                )
                for s in (status if r["loss"] else status[:-1])
            ),
            "Only transport errors may be repeated",
        )
        if r["loss"]:
            need(
                len(status) == 2
                and r["vision"] == dict(text="", stop="transport_loss"),
                "Invalid transport failure",
            )
        else:
            need(status[-1] == "received", "Missing first answer")
    return rows


def ledger(rows):
    status = Counter()
    for r in rows:
        v = r["vision"]
        if r["loss"]:
            status["transport_loss"] += 1
        elif v.get("stop") != "stop":
            stop = v.get("stop")
            status[
                "stop_" + stop
                if stop in ("length", "malformed_envelope", "content_filter")
                else "other_stop"
            ] += 1
        elif np.isfinite(parse(v)).all():
            status["complete"] += 1
        elif np.isfinite(parse(v)).any():
            status["partial"] += 1
        else:
            status["invalid_or_all_missing"] += 1
    usage = {}
    for label in ("prompt_tokens", "completion_tokens"):
        values = [
            u[label]
            for r in rows
            if isinstance(u := r["vision"].get("usage"), dict)
            and type(u.get(label)) is int
        ]
        usage[label] = dict(
            observed=len(values), sum_if_observed=sum(values) if values else None
        )
    return dict(
        disposition=dict(status),
        requests=sum(len(r["attempts"]) for r in rows),
        seconds=sum(a["seconds"] for r in rows for a in r["attempts"]),
        usage=usage,
    )


def score(panel, planfile, anchor, run, seal_hash):
    plan = load_plan(planfile, anchor)
    cfg = plan["config"]
    root = Path(panel)
    manifest = validated(root / "blind", plan["manifest"])
    answers = check_answers(run, manifest, anchor, seal_hash, plan)
    need(
        hashfile(root / "private/key.json") == plan["key_digest"],
        "Organizer key mismatch",
    )
    key = read(root / "private/key.json")
    rows = key["rows"]
    need(key["arm"] == plan["arm"], "Arm mismatch")
    for i, r in enumerate(answers):
        r["case"] = key["order"][i]
    z = decode(rows, answers, "vision")
    dry = cfg["mode"] == "dry"
    control = None
    if not dry and plan["arm"] == "direct":
        values = [
            dict(case=key["order"][i], values=panels.optical(imgs))
            for i, (_, imgs) in enumerate(panels.panels(root / "blind"))
        ]
        control = decode(rows, values, "values")
        control[:, :3] = np.where(control[:, :3] > 0, control[:, :3], np.nan)
        control[np.abs(control[:, 3]) > 180, 3] = np.nan
    result = analyze(
        rows,
        z,
        sum(r["loss"] for r in answers),
        optical=control,
        study=cfg["mode"] == "registered" and plan["arm"] == "direct",
        assumptions=cfg.get("assumptions_supported", False),
    )
    result.update(
        arm=plan["arm"],
        mode=cfg["mode"],
        plan_sha256=anchor,
        receipt_sha256=seal_hash,
        audit=ledger(answers),
        simulated_responses=dry,
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("template")
    buildp = sub.add_parser("build")
    buildp.add_argument("roster", type=Path)
    buildp.add_argument("--exclude", type=Path, action="append", default=[])
    buildp.add_argument("--no-wave", action="store_true")
    freeze = sub.add_parser("freeze")
    freeze.add_argument("panel", type=Path)
    group = freeze.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path)
    group.add_argument("--dry", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("blind", type=Path)
    run.add_argument("--port", type=int)
    bins = ("weights", "projector", "engine", "template")
    for name in bins:
        run.add_argument("--" + name, type=Path)
    scorer = sub.add_parser("score")
    scorer.add_argument("panel", type=Path)
    scorer.add_argument("run", type=Path)
    scorer.add_argument("--seal", required=True)
    for cmd in (run, scorer):
        cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument("--anchor", required=True)
    for cmd in (buildp, freeze, run, scorer):
        cmd.add_argument("--out", type=Path, required=True)
    a = parser.parse_args(argv)
    if a.step == "template":
        print(json.dumps(template(), indent=2))
    elif a.step == "build":
        print(build(a.roster, a.out, a.exclude, blank=a.no_wave))
    elif a.step == "freeze":
        print(ready(a.panel, {"mode": "dry"} if a.dry else read(a.config), a.out))
    elif a.step == "run":
        print(
            execute(
                a.blind,
                a.plan,
                a.anchor,
                a.out,
                port=a.port,
                binaries={k: getattr(a, k) for k in bins if getattr(a, k)},
            )
        )
    else:
        result = score(a.panel, a.plan, a.anchor, a.run, a.seal)
        with a.out.open("x") as f:
            print(json.dumps(result, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
