"""Import a CSV of independent, de-identified structured ECGs into an extension.

CSV columns: id,patient,age,sex,image,fc_bpm,qrs_ms
Supply one row per person. Use rendered 10-second simultaneous 12-lead PNGs
with the original calibration, or compatible npz signals. Empty targets are omitted.
The patient token stays local. Exclude overlaps with training data before export.
"""

import csv
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path


def convert(csv_file, out):
    source = Path(csv_file).resolve()
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    patients = set()
    images = set()
    ids = set()
    items = []
    gold = []
    with source.open(encoding="utf8", newline="") as f:
        for a in csv.DictReader(f):
            k = a["id"]
            if not re.fullmatch("[A-Za-z0-9_-]{1,100}", k) or k in ids:
                raise ValueError("Invalid or duplicate id")
            if not a["patient"].strip() or a["patient"] in patients:
                raise ValueError("One exam per patient")
            patients.add(a["patient"])
            ids.add(k)
            fp = (source.parent / a["image"]).resolve()
            if not fp.is_relative_to(source.parent) or fp.suffix not in (
                ".png",
                ".npz",
            ):
                raise ValueError("Use a local .png or .npz")
            filename = k + fp.suffix
            h = hashlib.sha256(fp.read_bytes()).hexdigest()
            if h in images:
                raise ValueError("Duplicate image")
            images.add(h)
            target = {
                field: float(a[field])
                for field in ("fc_bpm", "qrs_ms")
                if a[field].strip()
            }
            if not target or any(
                not math.isfinite(t) or t <= 0 for t in target.values()
            ):
                raise ValueError("Need a measurable target")
            if a["sex"] not in ("M", "F") or not 18 <= int(a["age"]) <= 120:
                raise ValueError("Invalid age or sex")
            shutil.copyfile(fp, out / filename)
            items.append(
                dict(
                    id=k,
                    age=int(a["age"]),
                    sex=a["sex"],
                    task="ECG",
                    file=filename,
                    sha256=h,
                )
            )
            gold.append(dict(id=k, tarefa="ECG", alvo=target))
    if not items:
        raise ValueError("Empty source")
    for name, rows in [("items", items), ("gold", gold)]:
        (out / (name + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    (out / "dataset.json").write_text(
        json.dumps(
            dict(
                name="Rate and QRS", source=source.name, version="1", split="external"
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    convert(*sys.argv[1:])
