"""One image at a time. Independent score stage. No hidden retry, web access or keys."""

import base64
import csv
import json
import runpy
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests

from . import __version__, protocol, strict
from .datasets import canonical, digest
from .placar import accept
from .protocolo import VIEWS, lines, write
from .scoring import official


def plugin(path, name):
    p = Path(path)
    if not p.is_file() or p.suffix != ".py":
        raise ValueError(f"Provide a local trusted .py file defining {name}")
    fn = runpy.run_path(str(p)).get(name)
    if not callable(fn):
        raise ValueError(f"Missing {name} in {p}")
    return fn


def image_tokens(usage):
    """Only accept explicit telemetry. Prompt totals include text and framing."""
    usage = usage or {}
    for details in (usage.get("prompt_tokens_details"), usage.get("input_tokens_details"), usage):
        value = details.get("image_tokens") if isinstance(details, dict) else None
        if type(value) is int and value >= 0:
            return value
    return None


def http_reader(endpoint, model, protocol_type):
    """OpenAI-compatible vision interface. Loopback only by design. No paid service or proxies."""
    target = urlparse(endpoint)
    if (
        target.scheme not in ["http", "https"]
        or target.hostname not in ["localhost", "127.0.0.1", "::1"]
        or target.username
        or target.password
        or target.query
        or target.fragment
    ):
        raise ValueError(
            "Use a loopback URL ending in /v1. Use your own adapter for another transport."
        )
    if target.hostname == "localhost":
        endpoint = endpoint.replace("localhost", "127.0.0.1", 1)

    def call(q):
        image = "data:image/png;base64," + base64.b64encode(q.png).decode("ascii")
        msg = [
            {"type": "text", "text": q.prompt},
            {"type": "image_url", "image_url": {"url": image}},
        ]
        payload = dict(
            model=model,
            messages=[dict(role="user", content=msg)],
            temperature=0,
            max_tokens=q.max_tokens,
        )
        if protocol_type == "llama.cpp":
            payload.update(
                seed=512,
                grammar=q.grammar,
                cache_prompt=True,
                chat_template_kwargs={"enable_thinking": False},
            )
        with requests.Session() as s:
            s.trust_env = False
            z = s.post(
                endpoint.rstrip("/") + "/chat/completions",
                json=payload,
                timeout=(10, 900),
                allow_redirects=False,
            )
            if z.status_code != 200:
                raise RuntimeError(
                    "Endpoint returned HTTP "
                    + str(z.status_code)
                    + ". Fix server and rerun to resume."
                )
            j = z.json()
        c = j["choices"][0]
        return (
            c["message"].get("content") or "",
            j.get("usage", {}),
            c.get("finish_reason"),
        )

    return call


def normalized(output, task, sex, parser=protocol):
    if isinstance(output, str):
        return parser.parse(output, dict(tarefa=task, sexo=sex))
    if isinstance(output, dict):
        a = accept(output, task)
        if a != output and output != {"abster": True}:
            raise ValueError(
                "Adapter returned unknown fields, invalid values or incorrect units. Use {} to abstain."
            )
        return a
    raise ValueError(
        "Return the compact string, a dictionary of canonical fields or {}"
    )


def read_submission(path):
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return d

    def invalid(k):
        raise ValueError("Non-finite number")

    return [
        json.loads(l, object_pairs_hook=unique, parse_constant=invalid)
        for l in Path(path).read_text().splitlines()
        if l.strip()
    ]


def validate(data, p, partial=False):
    tasks = {r["id"]: r["task"] for r in data.items}
    seen = set()
    for q in p:
        if set(q) != {"id", "vista", "resposta"}:
            raise ValueError("Expected only id, vista, resposta")
        tag = q["id"], q["vista"]
        if tag in seen or q["id"] not in tasks or q["vista"] not in VIEWS:
            raise ValueError("Duplicate, extraneous case or invalid view")
        seen.add(tag)
        if (
            not isinstance(q["resposta"], dict)
            or accept(q["resposta"], tasks[q["id"]]) != q["resposta"]
        ):
            raise ValueError("Invalid prediction. Use {} for an explicit abstention.")
    if not partial and len(seen) != len(tasks) * len(VIEWS):
        raise ValueError(
            f"Incomplete submission: {len(seen)}/{len(tasks) * 4}. Resume inference."
        )
    return seen


def run(
    data,
    out,
    *,
    model,
    endpoint="http://127.0.0.1:8000/v1",
    adapter=None,
    workers=1,
    edge=None,
    mode="chat",
    revision="unspecified",
    track="direct",
    predict=None,
):
    """Call an adapter with Request, or a local multimodal chat server. Save each completed row."""
    if edge is None:
        edge = 0 if data.form == "named-v2" else 512
    if (
        type(workers) != int
        or not 1 <= workers <= 128
        or edge not in [0, 512, 1024, 2048]
    ):
        raise ValueError("Check workers and edge")
    if not model or not model.strip():
        raise ValueError("Provide a model name")
    if predict and (adapter or revision == "unspecified"):
        raise ValueError("For Python callbacks set revision and omit adapter")
    using_http = not adapter and predict is None
    guarded = data.form == "named-v2"
    if guarded and (not using_http or mode not in ("llama.cpp", "chat")
                    or not revision.strip() or revision == "unspecified"):
        raise ValueError("named-v2 requires HTTP, a mode and an explicit model revision")
    fn = (
        http_reader(endpoint, model, mode)
        if using_http
        else predict or plugin(adapter, "predict")
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ident = dict(
        dataset=data.fingerprint,
        split=data.split,
        sdk=__version__,
        protocol="named-v2" if guarded else "1.1",
        form=data.form,
        model=model,
        revision=revision,
        track=track,
        mode=mode if using_http else "adapter",
        endpoint=endpoint if using_http else None,
        workers=workers,
        edge=edge,
        adapter=digest(Path(adapter).read_bytes()) if adapter else None,
        contract=canonical(
            {
                k: digest(Path(__file__).with_name(k + ".py").read_bytes())
                for k in [
                    "datasets",
                    "paper",
                    "protocol",
                    "named",
                    *(["strict"] if guarded else []),
                    "derived",
                    "protocolo",
                    "runner",
                    "placar",
                ]
            }
        ),
        opencv=__import__("cv2").__version__,
        numpy=__import__("numpy").__version__,
    )
    settings = out / "run.json"
    log = out / "raw.jsonl"
    if settings.exists():
        if json.loads(settings.read_text()) != ident:
            raise ValueError("Run settings changed. Use a fresh output directory.")
    elif any(out.iterdir()):
        raise ValueError("Nonempty output directory without run.json")
    else:
        write(settings, ident)
    if log.exists() and not log.read_bytes().endswith(b"\n"):
        b = log.read_bytes()
        (out / "interrupted_tail.bin").write_bytes(b[b.rfind(b"\n") + 1 :])
        log.write_bytes(b[: b.rfind(b"\n") + 1])
    prior = read_submission(log) if log.exists() else []

    def compact(r):
        return {k: r[k] for k in ["id", "vista", "resposta"]}

    def evaluate(raw, req, finish):
        if not guarded:
            return dict(resposta=normalized(raw, req.task, req.sex, data.protocol))
        status, prediction = strict.inspect(raw, req.task, req.sex, finish)
        return dict(resposta=prediction, status=status, task=req.task,
                    uniform_amplitudes=strict.uniform_amplitudes(prediction),
                    grammar_sha256=digest(req.grammar.encode()) if mode == "llama.cpp" else None,
                    max_tokens=req.max_tokens)

    pred = [compact(r) for r in prior]
    done = validate(data, pred, True)
    cases = {r["id"]: r for r in data.items}
    for r in prior:
        req = data.request(cases[r["id"]], r["vista"], edge)
        if (
            r["sha256"] != digest(req.png)
            or r["prompt"] != digest(req.prompt.encode())
            or any(k not in r or r[k] != value for k, value in
                   evaluate(r["raw"], req, r.get("finish")).items())
        ):
            raise ValueError("Cached prediction, image or parser mismatch")
    jobs = [(r, v) for v in VIEWS for r in data.items if (r["id"], v) not in done]

    def one(pair):
        a, v = pair
        q = data.request(a, v, edge)
        t = time.monotonic()
        result = fn(q)
        raw, usage, finish = result if using_http else (result, {}, None)
        return dict(
            id=a["id"],
            vista=v,
            **evaluate(raw, q, finish),
            raw=raw,
            usage=usage,
            image_tokens=image_tokens(usage),
            finish=finish,
            seconds=round(time.monotonic() - t, 5),
            sha256=digest(q.png),
            prompt=digest(q.prompt.encode()),
        )

    with log.open("a", buffering=1) as f, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, j) for j in jobs]
        try:
            for future in as_completed(futures):
                z = future.result()
                f.write(json.dumps(z, ensure_ascii=False, allow_nan=False) + "\n")
                if guarded:
                    prior.append(z)
                pred.append(compact(z))
                if len(pred) % 50 == 0:
                    print(len(pred), "/", len(data.items) * 4, flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    validate(data, pred)
    if guarded:
        report = strict.audit(prior)
        report["by_task"] = {
            task: strict.audit([r for r in prior if r["task"] == task])
            for task in sorted({r["task"] for r in prior})
        }
        report["passed"] = report["passed"] and all(
            part["passed"] for part in report["by_task"].values()
        )
        write(out / "format_audit.json", report)
        print("Format audit:", report["counts"], "All attempts retained.")
    pred.sort(key=lambda q: (q["id"], q["vista"]))
    lines(out / "predictions.jsonl", pred)
    print(
        f"{len(pred)} submitted rows, {len(done)} reused. Submit predictions.jsonl and run.json."
    )
    return pred


def score(data, p, out, *, metrics=(), bootstrap=2000):
    """Extensions only enter the supplementary section. All ten original events are immutable."""
    validate(data, p)
    if not 0 <= bootstrap <= 10000:
        raise ValueError("Use 0 to 10000 draws")
    gold = data.gold()
    summary, _ = official(gold, p, bootstrap)
    summary.update(
        input_hash=data.fingerprint,
        submission=canonical(sorted(p, key=lambda r: (r["id"], r["vista"]))),
        split=data.split,
        extensions={},
    )
    by = {(r["id"], r["vista"]): r["resposta"] for r in p}
    items = {item["id"]: item for item in data.items}
    for path in metrics:
        name = Path(path).stem
        if name in summary["extensions"]:
            raise ValueError("Duplicate metric")
        func = plugin(path, "compute")
        ext = {"code_sha256": digest(Path(path).read_bytes()), "views": {}}
        for v in VIEWS:
            records = [
                dict(
                    reference=g["alvo"].copy(),
                    prediction=by[g["id"], v].copy(),
                    task=g["tarefa"],
                    id=g["id"],
                    age=items[g["id"]]["age"],
                    sex=items[g["id"]]["sex"],
                    view=v,
                )
                for g in gold
            ]
            ext["views"][v] = func(json.loads(json.dumps(records)))
        summary["extensions"][name] = ext
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "scores.json", summary)
    from .reports import page

    page({"Run": summary}, out / "scorecard.html")
    with (out / "scores.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["condition", "event", "score", "lower_95", "upper_95"])
        for v, s in summary["placar"].items():
            for k, z in s.items():
                table.writerow([v, k] + ((z or []) + [None] * 3)[:3])
    print(data.split, "|", len(p), "| scores.json and scores.csv")
    print(
        "  ".join(
            f"{k}: {v[0]:.2f}" if v is not None else k + ": NA"
            for k, v in summary["placar"]["indice"].items()
        )
    )
    if data.split != "test":
        print("Practice or extension results only. Exclude from the held-out ranking.")
    return summary
