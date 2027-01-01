"""Paired synthetic rate task. Deterministic test doubles, no inference."""

import hashlib
from types import SimpleNamespace

import cv2
import numpy as np

from .sandbox import sandbox
from .synthetic import signal
from .vision_tracks import reader

PROGRAM = """
import cv2
import numpy as np
from scipy.signal import find_peaks
image = cv2.imread('/input/ecg.png', cv2.IMREAD_GRAYSCALE)
trace = (image[:80] < 100).argmax(axis=0)
peaks, _ = find_peaks(50.0 - trace, height=22, distance=150)
print(round(30000 / np.median(np.diff(peaks)), 2))
"""


def page(rate):
    # 10 s, 500 pixels/s, 12 horizontal strips.
    image = np.full((960, 5000), 255, np.uint8)
    for i, lead in enumerate(signal(rate)):
        points = np.column_stack((np.arange(5000), 80*i + 50 - 35*lead))
        cv2.polylines(image, [points.round().astype(np.int32)], False, 0, 2)
    return cv2.imencode(".png", image)[1].tobytes()


def step(request, history, track):
    if history:
        return "answer", float(history[-1][2])
    if track == "coding":
        return "python", PROGRAM
    # Stand-in for a model reading the R positions directly on the calibrated page.
    img = cv2.imdecode(np.frombuffer(request.png, np.uint8), cv2.IMREAD_GRAYSCALE)
    x = np.flatnonzero((img[:28] < 100).any(axis=0))
    groups = np.split(x, np.flatnonzero(np.diff(x) > 1) + 1)
    rr = float(np.median(np.diff([group.mean() for group in groups[1:-1]]))) * 2
    if track == "calculator":
        return "calculate", ["div", 60000, rr]
    return "answer", 60000 / rr


def validate():
    rows = []
    for rate in (48, 60, 73, 90, 117):
        png = page(rate)
        row = dict(target=rate, sha256=hashlib.sha256(png).hexdigest())
        for track in ("direct", "calculator", "coding"):
            predict = reader(track, step, budget=int(track != "direct"),
                             sandbox=sandbox if track == "coding" else None)
            measured = predict(SimpleNamespace(png=png))
            row[track] = round(measured, 3)
            if not abs(measured - rate) <= 1:
                raise AssertionError(row)
        rows.append(row)
    return rows


if __name__ == "__main__":
    import json
    print(json.dumps(validate(), indent=2))
