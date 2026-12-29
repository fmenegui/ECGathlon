"""Generate MIMIC baseline images locally. Never export any of these data."""

import argparse
import json
import os
import random
import secrets
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from ..paper import encode, make
from .pack import PROMPT, add_zip, row
from .pages import gerar

LEADS = "I II III AVR AVL AVF V1 V2 V3 V4 V5 V6".split()
AF = (
    "From the index sinus ECG alone, estimate the probability of at least one future ECG "
    "with a machine report of atrial fibrillation on days 1 through 365, in adults with repeat ECG follow-up. "
    'Return only JSON {"p_af365":number} with a probability in [0,1]. Use null if you abstain.'
)


def check(headers, index):
    required = {str(r["baseline_study_id"]) for r in index}
    if not index or len(required) != len(index):
        raise ValueError("Empty or duplicate index")
    d = {}
    for p in headers.rglob("*.hea"):
        if p.stem in required:
            if p.stem in d:
                raise RuntimeError("Ambiguous WFDB basename")
            d[p.stem] = p
    if len(d) != len(required):
        raise RuntimeError(
            f"Found {len(d)} of {len(required)} required WFDB headers. Stopping before scoring."
        )
    return d


def signal(rec):
    names = [s.strip().upper() for s in rec.sig_name]
    if (
        rec.fs != 500
        or rec.p_signal.shape != (5000, 12)
        or sorted(names) != sorted(LEADS)
    ):
        raise ValueError("Expected 12 channels at 500 Hz for 10 s")
    mult = {"mv": 1.0, "uv": 0.001, "µv": 0.001, "v": 1000.0}
    z = np.array(
        [
            rec.p_signal[:, names.index(t)] * mult[rec.units[names.index(t)].lower()]
            for t in LEADS
        ],
        dtype="float32",
    )
    if not np.isfinite(z).all() or np.max(abs(z)) > 6:
        raise ValueError(
            "Missing or out-of-range values. Audit before changing eligibility."
        )
    return z


def pack(index, root, dest, read):
    src = check(root, index)
    if dest.exists():
        raise FileExistsError(dest)
    random.SystemRandom().shuffle(index)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tmp = Path(temp) / "local"
        tmp.mkdir(mode=0o700)
        with (
            zipfile.ZipFile(tmp / "blind.zip", "x") as z,
            (tmp / "key.jsonl").open("x") as f,
        ):
            items = []
            for r in index:
                ident = secrets.token_hex(16)
                path = src[str(r["baseline_study_id"])]
                rec = read(str(path.with_suffix("")))
                if str(rec.record_name) != path.stem:
                    raise ValueError("Record name mismatch")
                images = []
                for j, im in enumerate(
                    gerar(make(signal(rec), "B"), False, ident, "HQ", "escala35")
                ):
                    file = f"images/{ident}_{j + 1}.png"
                    add_zip(z, file, encode(im))
                    images.append(file)
                items.append(dict(id=ident, prompt=PROMPT + AF, images=images))
                if r["target"] not in [0, 1]:
                    raise ValueError("Invalid outcome")
                f.write(row(dict(id=ident, p_af365=r["target"])))
            add_zip(z, "items.jsonl", "".join(row(x) for x in items))
        tmp.rename(dest)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("index", type=Path)
    ap.add_argument("wfdb_root", type=Path)
    ap.add_argument("private_output", type=Path)
    a = ap.parse_args()
    index = list(map(json.loads, a.index.open()))
    import wfdb

    pack(index, a.wfdb_root, a.private_output, wfdb.rdrecord)
