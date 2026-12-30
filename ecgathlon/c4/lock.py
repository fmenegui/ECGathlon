"""Create an immutable-design handoff. Digests are commitments, not proof of identity."""

import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from ..datasets import digest, resolve
from ..protocolo import write
from ..runner import read_submission
from . import panels, reader
from .development import SEED
from .evaluation import _unique, disjoint_pairs, references

FORMAT = "c4-internal-v1"
ORDER = 20261230
SHA = re.compile("[a-f0-9]{64}")
MODEL_FIELDS = (
    "model",
    "revision",
    "engine",
    "hardware",
    "driver",
    "chat_template",
    "precision",
    "training_cutoff",
    "pretraining_overlap",
    "processor",
    "backend_defaults",
    "selection",
    "cost_basis",
    "run_id",
)
ARTIFACTS = (
    "weights_sha256",
    "projector_sha256",
    "engine_sha256",
    "template_sha256",
    "protocol_sha256",
    "environment_sha256",
    "governance_sha256",
    "synthetic_test_sha256",
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)


def hashfile(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def hashed(value):
    return digest(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    )


def software():
    root = Path(__file__).resolve().parents[1]
    return dict(
        code=hashed(
            {
                f.relative_to(root).as_posix(): hashfile(f)
                for f in sorted(root.rglob("*.py"))
            }
        ),
        python=platform.python_version(),
        numpy=np.__version__,
        opencv=cv2.__version__,
        requests=version("requests"),
        scipy=version("scipy"),
    )


def contract():
    return dict(
        protocol=FORMAT,
        layout="B",
        panels=4,
        prompt=[reader.READ, reader.FINAL],
        grammar=reader.GRAM,
        max_tokens=58,
        context_target=16384,
        visual_limit_per_tile=2560,
        temperature=0,
        seed=SEED,
        order_seed=ORDER,
        assistance=False,
        cache_prompt=False,
        repeats=1,
        transport_retries=1,
        loss_limit_percent=5,
        software=software(),
    )


def template():
    return dict(
        mode="exploratory",
        **{k: "" for k in MODEL_FIELDS + ARTIFACTS},
        context_verified=False,
        isolated=False,
        source_terms_checked=False,
        registration_sha256=None,
        assumptions_supported=False,
        review_sha256=None,
    )


def valid_config(config):
    mode = config.get("mode")
    if mode == "dry":
        need(config == {"mode": "dry"}, "Dry rehearsal takes no other settings")
        return
    need(
        mode in ("exploratory", "registered") and set(config) == set(template()),
        "Unexpected fields or mode",
    )
    for k in MODEL_FIELDS:
        need(
            isinstance(config[k], str)
            and config[k].strip()
            and config[k].strip().lower() not in ("todo", "tbd", "pending"),
            "Complete " + k,
        )
    need(
        re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", config["revision"]),
        "Use the immutable model revision",
    )
    for k in ARTIFACTS:
        need(SHA.fullmatch(str(config[k])), "Missing file digest: " + k)
    for k in ("context_verified", "isolated", "source_terms_checked"):
        need(config[k] is True, "Check " + k)
    if mode == "registered":
        need(
            SHA.fullmatch(str(config["registration_sha256"])),
            "Provide registration receipt digest",
        )
    else:
        need(
            config["registration_sha256"] is None,
            "Use registered mode to declare a receipt",
        )
    need(type(config["assumptions_supported"]) is bool, "Declare statistical review")
    if config["assumptions_supported"]:
        need(
            SHA.fullmatch(str(config["review_sha256"])),
            "Supply a documented independence and exchangeability assessment",
        )


def match_ids(rows):
    return [[rows[a]["case"], rows[b]["case"]] for a, b in disjoint_pairs(rows, SEED)]


def build(roster, out, others=(), *, blank=False):
    """Render once. Only sequential aliases, PNGs and their hashes cross the boundary."""
    rows = read_submission(roster)
    need(all(r.get("layout") == "B" for r in rows), "Only fixed B is implemented")
    need(
        all(type(r.get("site")) is str and r["site"].strip() for r in rows),
        "A site is required",
    )
    pairs = match_ids(rows)
    need(pairs, "No pairs")
    allowed = (
        "case",
        "codes",
        "reference",
        "site",
        "layout",
        "device",
        "recorded_sex",
        "age_band",
        "source_vectors",
    )
    keys = [{k: r[k] for k in allowed if k in r} for r in rows]
    references(keys)
    for field in ("source_vectors", "device", "age_band", "recorded_sex"):
        need(len({field in r for r in keys}) == 1, "Heterogeneous clinical metadata")
    if "source_vectors" in keys[0]:
        need(
            all(len(r["source_vectors"]) == 2 for r in keys),
            "Expected two reference vectors",
        )
        for j in range(2):
            references([{"reference": r["source_vectors"][j]} for r in keys])
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    (root / "private").mkdir()
    (root / "blind").mkdir()
    panels.check_splits(roster, *others)
    order = np.random.default_rng(ORDER).permutation(sorted(r["case"] for r in rows))
    lookup = {r["case"]: r for r in rows}
    manifest = []
    for i, original in enumerate(order):
        alias = f"e{i:06d}"
        file = resolve(Path(roster).resolve().parent, lookup[original]["signal"])
        with np.load(file, allow_pickle=False) as data:
            array = np.asarray(data["signal"], dtype=np.float32)
        images = panels.tiles(array, hide_wave=blank)
        for j, blob in enumerate(images):
            (root / "blind" / f"{alias}_{j}.png").write_bytes(blob)
        manifest.append(dict(case=alias, png_sha256=[digest(b) for b in images]))
    if blank:
        need(
            len({tuple(m["png_sha256"]) for m in manifest}) == 1,
            "No-wave images must be identical",
        )
    else:
        need(
            len({tuple(m["png_sha256"]) for m in manifest}) == len(rows),
            "Duplicate rendered ECG",
        )
    key = dict(
        rows=keys,
        pairs=pairs,
        order=order.tolist(),
        arm="no_wave" if blank else "direct",
        exclusion_files=[hashfile(p) for p in others],
        roster_sha256=hashfile(roster),
    )
    write(root / "private/key.json", key)
    write(root / "blind/manifest.json", manifest)
    write(
        root / "private/build.json",
        dict(
            key=hashfile(root / "private/key.json"),
            manifest=hashfile(root / "blind/manifest.json"),
            software=software(),
        ),
    )
    return dict(
        n=len(keys),
        pairs=len(pairs),
        unmatched=len(keys) - 2 * len(pairs),
        arm=key["arm"],
    )


def validated(blind, manifest_hash):
    folder = Path(blind)
    file = folder / "manifest.json"
    need(hashfile(file) == manifest_hash, "Manifest mismatch")
    roster = read(file)
    names = {"manifest.json"}
    for i, r in enumerate(roster):
        need(r["case"] == f"e{i:06d}", "Unexpected alias")
        names.update(f"e{i:06d}_{j}.png" for j in range(4))
    need(
        {f.name for f in folder.iterdir()} == names
        and all(f.is_file() and not f.is_symlink() for f in folder.iterdir()),
        "Unexpected file in blind handoff",
    )
    return roster


def ready(panel, config, output):
    root = Path(panel)
    valid_config(config)
    key = read(root / "private/key.json")
    built = read(root / "private/build.json")
    need(
        built["software"] == software()
        and built["key"] == hashfile(root / "private/key.json")
        and built["manifest"] == hashfile(root / "blind/manifest.json"),
        "Panel build changed",
    )
    need(key["pairs"] == match_ids(key["rows"]) and key["pairs"], "Pairs changed")
    sha = hashfile(root / "blind/manifest.json")
    manifest = validated(root / "blind", sha)
    need(len(manifest) == len(key["rows"]) == len(key["order"]), "Counts changed")
    wanted = (
        np.random.default_rng(ORDER)
        .permutation(sorted(r["case"] for r in key["rows"]))
        .tolist()
    )
    need(key["order"] == wanted, "Presentation order changed")
    need(
        sum(1 for _ in panels.panels(root / "blind")) == len(wanted),
        "Check rendered panels",
    )
    config_digest = hashed(config)
    plan = dict(
        contract=contract(),
        manifest=sha,
        arm=key["arm"],
        config=config,
        config_digest=config_digest,
        key_digest=hashfile(root / "private/key.json"),
        created=utc(),
        n=len(wanted),
    )
    need(
        not Path(output).resolve().is_relative_to((root / "blind").resolve()),
        "Write plan outside blind directory",
    )
    with Path(output).open("x", encoding="utf-8") as f:
        print(json.dumps(plan, sort_keys=True, allow_nan=False, indent=2), file=f)
    return hashfile(output)


def load_plan(path, expected):
    need(hashfile(path) == expected, "Unexpected pre-run commitment")
    plan = read(path)
    valid_config(plan["config"])
    need(
        plan["contract"] == contract()
        and plan["config_digest"] == hashed(plan["config"]),
        "Software or contract mismatch",
    )
    need(plan["arm"] in ("direct", "no_wave"), "Unknown study arm")
    return plan
