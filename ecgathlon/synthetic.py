"""Algorithmic fixtures only. No sampled waveforms or clinical labels."""

import atexit
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .protocolo import CATS, COR, SETS, TOL, lines, write


def signal(rate=70, width=1.0):
    """A periodic pulse train for exercising the renderer and image reader."""
    t = np.arange(5000) / 500
    phase = (t * rate / 60 + 0.5) % 1 - 0.5
    beat = sum(
        amp * np.exp(-0.5 * ((phase - pos) / (scale * width)) ** 2)
        for amp, pos, scale in [
            (0.12, -0.19, 0.03),
            (-0.18, -0.035, 0.01),
            (1.0, 0, 0.012),
            (-0.26, 0.032, 0.012),
            (0.27, 0.29, 0.06),
        ]
    )
    return (np.cos(np.arange(12)[:, None] / 2) * beat).astype(np.float32)


@lru_cache(maxsize=1)
def smoke():
    """Build an ephemeral four-item panel with support for every scoring block."""
    temp = TemporaryDirectory(prefix="ecgathlon-synthetic-")
    atexit.register(temp.cleanup)
    root = Path(temp.name)
    write(
        root / "dataset.json",
        dict(name="Synthetic smoke", source="ecgathlon.synthetic", version="1"),
    )
    items, gold = [], []
    for i in range(4):
        case = f"toy{i}"
        task = "COR" if i else "ECG"
        age = 50
        if i:
            file = case + ".png"
            # Artificial strokes test the transport, not coronary physiology.
            page = np.full((600, 800), 255, np.uint8)
            for j, lead in enumerate(signal(50 + i * 10)):
                page[
                    25 + j * 50 - (lead[::10] * 20).astype(int), 150 + np.arange(500)
                ] = 20
            if not cv2.imwrite(str(root / file), page):
                raise OSError("Cannot write test panel")
            target = {k: int(j == i - 1) for j, k in enumerate(COR)}
        else:
            file = case + ".npz"
            np.savez(root / file, signal=signal())
            target = {key: scale for key, scale in TOL.items()}
            target.update(
                fc_bpm=70,
                rr_ms=857,
                pr_ms=150,
                p_ms=90,
                qrs_ms=95,
                qt_ms=403,
                qtcf_ms=424,
            )
            target.update({key: vals[0] for key, vals in CATS.items()})
            target.update({key: [vals[0]] for key, vals in SETS.items()})
        items.append(dict(id=case, age=age, sex="F", task=task, file=file))
        gold.append(
            dict(id=case, tarefa=task, alvo=target, **({"bloco": "toy"} if i else {}))
        )
    lines(root / "items.jsonl", items)
    lines(root / "gold.jsonl", gold)
    return root
