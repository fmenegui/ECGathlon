"""Organizer-side preparation and independent, read-only panel verification."""

import json
from pathlib import Path

import cv2
import numpy as np

from ..datasets import ID, digest, resolve
from ..paper import make
from ..protocolo import write
from ..runner import read_submission
from .evaluation import _cases, _stratum, references
from .optical import measure, recover

TILES = ((0, 0), (0, 1632), (1120, 0), (1120, 1632))


def tiles(signal, *, hide_wave=False):
    sheet = make(signal, "D" if hide_wave else "B")
    return [
        cv2.imencode(".png", sheet[y : y + 1632, x : x + 1120].copy())[1].tobytes()
        for x, y in TILES
    ]


def optical(blobs):
    tiles = [
        cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE) for b in blobs
    ]
    sheet = np.hstack([np.vstack(tiles[:2]), np.vstack(tiles[2:])])
    return [int(round(x)) if np.isfinite(x) else None for x in measure(recover(sheet))]


def validate_case(case):
    if not isinstance(case, str) or not ID.fullmatch(case) or case == "infrastructure":
        raise ValueError("Use opaque letters, digits, hyphens or underscores")


def check_splits(*rosters):
    """Audit all local splits together. Input tokens must be harmonized by the custodian."""
    seen = {k: set() for k in ("case", "patient", "signal")}
    for path in rosters:
        root = Path(path).resolve().parent
        rows = read_submission(path)
        _cases(rows)
        for r in rows:
            validate_case(r["case"])
            file = resolve(root, r["signal"])
            if file.suffix != ".npz":
                raise ValueError("Supply an NPZ signal in mV")
            with np.load(file, allow_pickle=False) as f:
                x = np.asarray(f["signal"], dtype="<f4")
            if (
                x.shape != (12, 5000)
                or not np.isfinite(x).all()
                or np.abs(x).max() > 6
                or np.ptp(x, axis=1).min() < 0.05
            ):
                raise ValueError("Invalid waveform shape, amplitude or flat lead")
            keys = dict(
                case=r["case"], patient=r["patient"], signal=digest(x.tobytes())
            )
            for k, v in keys.items():
                if not isinstance(v, str) or not v.strip() or v in seen[k]:
                    raise ValueError(f"Missing or repeated {k} within or across splits")
                seen[k].add(v)
    return len(seen["case"])


def prepare(roster, out, others=()):
    """Create distinct directories for participants and the scoring custodian."""
    roster = Path(roster).resolve()
    check_splits(roster, *others)
    rows = read_submission(roster)
    keys = [
        {k: r[k] for k in ("case", "codes", "reference", "site", "layout") if k in r}
        for r in rows
    ]
    for r in keys:
        _stratum(r, False)
        if "layout" in r or "site" in r:
            _stratum(r, True)
    references(keys)
    dst = Path(out)
    dst.mkdir(parents=True, exist_ok=False)
    blind = dst / "blind"
    blind.mkdir()
    (dst / "private").mkdir()
    manifest = []
    for r in rows:
        with np.load(resolve(roster.parent, r["signal"]), allow_pickle=False) as f:
            blocks = tiles(f["signal"].astype(np.float32))
        for j, b in enumerate(blocks):
            (blind / f"{r['case']}_{j}.png").write_bytes(b)
        manifest.append(dict(case=r["case"], png_sha256=[digest(b) for b in blocks]))
    write(dst / "private" / "reference.json", keys)
    write(blind / "manifest.json", manifest)
    return len(keys)


def panels(directory):
    root = Path(directory).resolve()
    manifest = json.loads(resolve(root, "manifest.json").read_text())
    _cases(manifest)
    for r in manifest:
        if set(r) != {"case", "png_sha256"}:
            raise ValueError("Unexpected manifest fields")
        case = r["case"]
        if case == "infrastructure":  # reserved historical warmup entry
            continue
        validate_case(case)
        blobs = [resolve(root, f"{case}_{j}.png").read_bytes() for j in range(4)]
        if r["png_sha256"] != [digest(b) for b in blobs]:
            raise ValueError("Panel hash mismatch")
        for blob in blobs:
            img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)
            if (
                not blob.startswith(b"\x89PNG\r\n\x1a\n")
                or img is None
                or img.shape != (1632, 1120)
                or img.dtype != np.uint8
            ):
                raise ValueError("Expected a fixed-size grayscale PNG")
        yield case, blobs
