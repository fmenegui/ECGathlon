"""Create local age/sex and matched-pair tasks from authorized inputs."""

import io
import json
import random
import secrets
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from ..paper import encode, make
from .pages import gerar

PROMPT = "The four panels are one standard 12-lead ECG. Leads I II III, aVR aVL aVF, V1 V2 V3 and V4 V5 V6, respectively. Each lead is 10 s at 25 mm/s and 10 mm/mV. "
PILOT = "One simultaneous 12-lead ECG in standard 3 by 4 layout (first 2.5 s in each lead) and 10 s lead II, 25 mm/s and 10 mm/mV. "
TARGET = 'For a blinded research benchmark estimate chronological age in years and the probability that the dataset records female sex (0 to 1) from the tracing alone. Return only JSON {"age":number,"p_f":number}. Use null if you abstain.'


def code(d):
    return json.dumps(d, separators=(",", ":"), allow_nan=False)


def row(m):
    return code(m) + "\n"


def imgbytes(im):
    f = io.BytesIO()
    im.save(f, format="PNG", compress_level=4)
    return f.getvalue()


def montage(sig):
    # 4 px/mm. All short leads aligned to t=0.
    im = Image.new("L", (1144, 592), 255)
    a = ImageDraw.Draw(im)
    for x in range(12, 1134, 4):
        a.line((x, 8, x, 584), 210 if (x - 12) % 20 == 0 else 239)
    for y in range(8, 585, 4):
        a.line((12, y, 1132, y), 210 if (y - 8) % 20 == 0 else 239)
    names = "I II III aVR aVL aVF V1 V2 V3 V4 V5 V6".split()
    for idx, n in enumerate(list(range(12)) + [1]):
        long = idx == 12
        x = 44 + 280 * (idx // 3) if not long else 44
        y = 84 + 144 * (idx % 3) if not long else 516
        a.text((x - 28, y - 65), names[n], fill=20)
        a.line(
            (x - 26, y, x - 23, y, x - 23, y - 40, x - 9, y - 40, x - 9, y, x - 4, y),
            30,
            1,
        )
        vals = sig[n, : (5000 if long else 1250)]
        a.line(
            [(x + float(i) / 5, y - 40 * float(v)) for i, v in enumerate(vals)],
            5,
            width=1,
        )
    return im


def add_zip(z, path, blob):
    i = zipfile.ZipInfo(path)
    i.external_attr = 0o100644 << 16
    z.writestr(i, blob)


QUESTION = (
    "Two adults matched for recorded sex and similar age, with similar delay to repeat ECG. A is first, B second. "
    "Each image shows one baseline ECG in sinus rhythm. "
    + PILOT
    + "Exactly one has an atrial fibrillation code on the first subsequent ECG taken on a later date within 365 days. "
    "The other has a sinus code on that subsequent ECG. Which person is more likely to have the AF code? "
    'Return only JSON {"p_A":number} with the estimated probability between 0 and 1 that it is A.'
)


def pack(records, directory, *, paired=False, pilot=False):
    """Build local images and separate keys. In paired mode the positive signal comes first in each input tuple."""
    records = list(records)
    if not records:
        raise ValueError("Supply records")
    rng = random.SystemRandom()
    rng.shuffle(records)
    directory = Path(directory)
    directory.mkdir(mode=0o700, exist_ok=False, parents=True)
    items = []
    seen = set()
    with (
        zipfile.ZipFile(directory / "blind.zip", "x") as z,
        (directory / "key.jsonl").open("x") as f,
    ):
        for rec in records:
            k = secrets.token_hex(16)
            if paired:
                positive, negative = rec
                target = rng.randrange(2)
                order = (positive, negative) if target else (negative, positive)
                blocks = [imgbytes(montage(x)) for x in order]
                prompt = QUESTION
                key = dict(target=target)
            else:
                x, age, sex, group = rec
                if (
                    group not in ("primary", "external", "overlap")
                    or sex not in ("F", "M")
                    or not 0 <= age <= 120
                ):
                    raise ValueError("Invalid age, sex or cohort")
                blocks = (
                    [imgbytes(montage(x))]
                    if pilot
                    else [
                        encode(a)
                        for a in gerar(make(x, "B"), False, k, "HQ", "escala35")
                    ]
                )
                prompt = (PILOT if pilot else PROMPT) + TARGET
                key = dict(
                    age=float(age), p_f=int(sex == "F"), group=group, pilot=pilot
                )
            names = []
            for j, blob in enumerate(blocks):
                name = f"images/{k}_{j}.png"
                names.append(name)
                add_zip(z, name, blob)
            from ..datasets import digest

            signature = digest(b"".join(blocks))
            if signature in seen:
                raise ValueError("Repeated item")
            seen.add(signature)
            items.append(dict(id=k, images=names, prompt=prompt))
            f.write(row(dict(id=k, **key)))
        add_zip(z, "items.jsonl", "".join(map(row, items)))
