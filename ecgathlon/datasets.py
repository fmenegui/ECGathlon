"""A dataset is a small directory, or the existing organizer directory.
Input-side code never opens a target file. Only score() needs a key.
"""

import json
import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from . import named, protocol, strict
from .paper import degrade, encode, make, resize, seedof
from .protocolo import VIEWS, lines, rows, write
from .synthetic import smoke

ID = re.compile("[A-Za-z0-9_-]{1,100}")


def digest(x):
    return sha256(x).hexdigest()


def canonical(d):
    return digest(
        json.dumps(
            d,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    )


def resolve(root, name):
    p = (root / name).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError("File outside dataset or missing: " + str(name))
    return p


def validate(r):
    if set(r) - {"id", "task", "age", "sex", "file", "sha256"}:
        raise ValueError("Unexpected input key. Keep labels separate.")
    if (
        not ID.fullmatch(r["id"])
        or r["sex"] not in ("M", "F")
        or type(r["age"]) != int
        or not 0 <= r["age"] <= 120
        or r["task"] not in ("ECG", "COR")
    ):
        raise ValueError("Invalid id, age, sex or task")
    if Path(r["file"]).suffix.lower() not in (".npz", ".png"):
        raise ValueError("Use PNG or 12 x 5000 npz in mV")
    if r["task"] == "COR" and not r["file"].lower().endswith(".png"):
        raise ValueError("Coronary images require the 3x4 PNG")


def same_sha(p, h):
    actual = digest(p.read_bytes())
    if h and actual != h:
        raise ValueError(f"Image or reference changed: {p.name}")
    return actual


@dataclass(frozen=True)
class Request:
    png: bytes
    age: int
    sex: str
    task: str
    prompt: str
    grammar: str
    max_tokens: int


class Dataset:
    def __init__(self, location="smoke", form="positional"):
        if form not in ("positional", "named", "named-v2"):
            raise ValueError("Unknown form")
        self.form = form
        self.protocol = {"positional": protocol, "named": named, "named-v2": strict}[form]
        self.location = str(location)
        self.root = smoke() if str(location) == "smoke" else Path(location).resolve()
        self.organizer = (self.root / "dados/novo/itens.jsonl").is_file()
        # Optional trusted fingerprints are supplied externally by the organizer.
        pin = os.environ.get("ECGATHLON_FINGERPRINTS")
        self.release = json.loads(Path(pin).read_text()) if pin else {}
        if self.organizer and not all(
            self.release.get(k) for k in ("input_test", "novo", "cor_test")
        ):
            raise ValueError(
                "Set ECGATHLON_FINGERPRINTS to the original trusted release file"
            )
        if self.organizer:
            self.info = {
                "name": "ECGathlon 1.1",
                "source": "PTB-XL and Chongqing",
                "version": "1.1",
                "split": "test",
            }
            self.items = []
            for part, subdir, ext in [
                ("novo", "signals", ".npz"),
                ("cor_test", "hq", ".png"),
            ]:
                for a in rows(self.root / f"dados/{part}/itens.jsonl"):
                    self.items.append(
                        dict(
                            id=a["id"],
                            task=a["tarefa"],
                            age=a["idade"],
                            sex=a["sexo"],
                            file=f"dados/{part}/{subdir}/{a['id']}{ext}",
                        )
                    )
            self.keys = [
                self.root / f"dados/{part}/gabarito.jsonl"
                for part in ("novo", "cor_test")
            ]
        else:
            self.info = json.loads(resolve(self.root, "dataset.json").read_text())
            if not all(self.info.get(k) for k in ("name", "source", "version")):
                raise ValueError("Dataset needs a name, source, version")
            self.items = rows(resolve(self.root, "items.jsonl"))
            self.keys = [self.root / "gold.jsonl"]
        if not self.items or len({a["id"] for a in self.items}) != len(self.items):
            raise ValueError("Empty or duplicate examination")
        for a in self.items:
            validate(a)
            a["sha256"] = same_sha(resolve(self.root, a["file"]), a.get("sha256"))
        self.items.sort(key=lambda a: seedof("ecg-11-sdk-" + a["id"]))
        self.fingerprint = canonical(
            [{k: v for k, v in a.items() if k != "file"} for a in self.items]
        )
        self.split = "synthetic" if str(location) == "smoke" else "custom"
        for k in ["practice", "smoke", "test", "blind_test"]:
            if self.release.get("input_" + k) == self.fingerprint:
                self.split = k
        if (
            self.release.get("input_test")
            and self.info.get("input_digest") == self.release["input_test"]
            and self.split != "blind_test"
        ):
            raise ValueError("Modified blind test corpus")
        if (
            self.info.get("blind_digest")
            and self.info["blind_digest"] != self.fingerprint
        ):
            raise ValueError("Modified blind corpus")
        if self.organizer and self.release.get("input_test") and self.split != "test":
            raise ValueError("Modified test corpus")

    def has_key(self):
        return all(p.is_file() for p in self.keys)

    def gold(self):
        if not self.has_key():
            raise ValueError(
                "This bundle is blind. Return predictions.jsonl and run.json to the organizer."
            )
        if self.organizer:
            for p, k in zip(self.keys, ["novo", "cor_test"]):
                same_sha(p, self.release[k])
        elif self.split in ("practice", "smoke"):
            same_sha(self.keys[0], self.release["practice"])
        elif self.split in ("test", "blind_test"):
            raise ValueError("For official scoring use the organizer directory")
        labels = [a for p in self.keys for a in rows(resolve(self.root, p))]
        ids = {a["id"]: a["task"] for a in self.items}
        if self.split == "smoke":
            labels = [r for r in labels if r["id"] in ids]
        if {a["id"]: a["tarefa"] for a in labels} != ids or len(labels) != len(ids):
            raise ValueError("Case/task mismatch in key")
        for g in labels:
            if not g["alvo"]:
                raise ValueError("Empty target")
            if g["tarefa"] == "COR":
                if not g.get("bloco") or sorted(g["alvo"].values()) != [0, 0, 1]:
                    raise ValueError("Need one-hot targets and a trio key")
                g.setdefault("alta", "unknown")
                g.setdefault("janela", "unknown")
                g.setdefault("consistente", False)
        return labels

    def request(self, a, v, edge):
        if v not in VIEWS:
            raise ValueError("Unknown view")
        path = resolve(self.root, a["file"])
        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as f:
                im = make(f["signal"], "B")
        else:
            im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise ValueError("Unreadable image")
        cor = a["task"] == "COR"
        pixels = encode(resize(degrade(im, v, a["id"]), edge))
        prompt = (
            self.protocol.CARD if cor else self.protocol.PROMPT
        ) + f"\nAge {a['age']} years, sex {a['sex']}."
        if self.protocol is strict:
            prompt = (f"Age {a['age']} years, recorded sex {a['sex']}.\n"
                      + (strict.CARD if cor else strict.PROMPT))
        return Request(
            pixels,
            a["age"],
            a["sex"],
            a["task"],
            prompt,
            self.protocol.grammar(cor),
            strict.LIMITS[a["task"]] if self.protocol is strict else (24 if cor else 650),
        )

    def export(self, out):
        """Ship fixed HQ images instead of source signals or keys. Read the access note."""
        dst = Path(out)
        dst.mkdir(exist_ok=False, parents=True)
        (dst / "images").mkdir()
        items = []
        for a in self.items:
            req = self.request(a, "HQ", 0)
            f = f"images/{a['id']}.png"
            (dst / f).write_bytes(req.png)
            items.append(dict(a, file=f, sha256=digest(req.png)))
        lines(dst / "items.jsonl", items)
        write(
            dst / "dataset.json",
            dict(
                version=self.info["version"],
                source="Organizer",
                blind_digest=canonical(
                    [{k: v for k, v in a.items() if k != "file"} for a in items]
                ),
                split="blind",
                name="Blind panel",
                input_digest=self.fingerprint,
            ),
        )
        print(
            len(items),
            "HQ PNG files. No signals, labels or triplet assignments. Treat test inputs as restricted.",
        )
