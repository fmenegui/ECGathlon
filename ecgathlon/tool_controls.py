"""Paired development controls. Model callbacks must start fresh on each call."""
import inspect
import json
import math
import random

import cv2
import numpy as np

from .c4 import optical
from .sandbox import sandbox

FIELDS = ("hr_bpm", "qrs_ms", "qt_ms", "axis_deg")


def sheet(panels):
    """Dev100 order is left top, left bottom, right top, right bottom."""
    images = [cv2.imdecode(np.frombuffer(b, np.uint8), 0) for b in panels]
    if len(images) != 4 or any(a is None or a.shape != (1632, 1120) for a in images):
        raise ValueError("Expected four Dev100 panels")
    page = np.hstack([np.vstack(images[:2]), np.vstack(images[2:])])
    ok, png = cv2.imencode(".png", page)
    if not ok:
        raise ValueError("PNG encoding failed")
    return png.tobytes()


def positive_control(panels):
    """Check pixel transport and optical parity. Never expose this code to the model."""
    import hashlib
    png = sheet(panels)
    img = cv2.imdecode(np.frombuffer(png, np.uint8), 0)
    program = inspect.getsource(optical) + """
import json, hashlib
page = cv2.imread('/input/ecg.png', 0)
values = measure(recover(page))
print(json.dumps([hashlib.sha256(page.tobytes()).hexdigest(),
                  [float(x) if np.isfinite(x) else None for x in values]]))
"""
    digest, values = json.loads(sandbox(png, program))
    if digest != hashlib.sha256(img.tobytes()).hexdigest():
        raise ValueError("Pixel mismatch")
    expected = optical.measure(optical.recover(img))
    np.testing.assert_allclose(np.array(values, float), expected, atol=1e-6, rtol=0)
    return values


def _numeric(text):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Repeated key")
        return dict(pairs)

    obj = json.loads(text, object_pairs_hook=unique)
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        raise ValueError("Expected the four measurement keys")
    for k, v in obj.items():
        if type(v) not in (float, int) or not math.isfinite(v):
            raise ValueError("Expected finite numbers")
        if not (-180 <= v <= 180 if k == "axis_deg" else v > 0):
            raise ValueError("Check units and ranges")
    return {k: obj[k] for k in FIELDS}


def experiment(cases, generate, answer, review, *, seed, execute=sandbox):
    """One item per person. Each callback must use a fresh model context.

    generate(panels, failures, max_tokens) returns source. review(panels) returns
    a visual draft. answer(panels, draft, measurements) returns a final prediction.
    The answer callback never receives the arm label, code or donor identity.
    """
    if len(cases) < 2:
        raise ValueError("Need at least two distinct people")
    pages = [sheet(p) for p in cases]
    if len(set(pages)) != len(pages):
        raise ValueError("Duplicate page")
    rng = random.Random(seed)
    order = list(range(len(cases)))
    rng.shuffle(order)
    donor = dict(zip(order, order[1:] + order[:1]))
    rows = []
    for i, panels in enumerate(cases):
        direct = answer(panels, None, None)
        neutral = answer(panels, review(panels), None)
        history = []
        own = swapped = None
        for attempt in range(1, 5):
            code = generate(panels, tuple(history), 4096)
            try:
                own = _numeric(execute(pages[i], code))
                break
            except (ValueError, OverflowError, TimeoutError) as exc:
                history.append((code, str(exc)[:320]))
        if own is not None:
            # Re-run the exact same program on a different image. No repair on donor.
            try:
                swapped = _numeric(execute(pages[donor[i]], code))
            except (ValueError, OverflowError, TimeoutError):
                pass
        values = [("real", own), ("swapped", swapped)]
        rng.shuffle(values)
        row = dict(direct=direct, neutral=neutral, attempts=attempt,
                   own_ok=own is not None, donor_ok=swapped is not None)
        for arm, result in values:
            row[arm] = answer(panels, None, result) if result is not None else {}
        rows.append(row)
    n = len(rows)
    good = sum(r["own_ok"] for r in rows)
    both = sum(r["donor_ok"] for r in rows)
    return dict(rows=rows, n=n, valid=good, paired=both,
                coding_evaluable=5*good >= 4*n, contrast_evaluable=5*both >= 4*n)
