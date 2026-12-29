"""Controlled time factors, experimental extension of the four-field instrument.
Uses raw public samples for rendering only. Readers see only pixels.
"""

import hashlib
import json

import cv2
import numpy as np

from ..protocolo import LEADS
from . import reader as run
from .optical import measure

FACTORS = {"base": (1.0, 1.0)}
for tag, s in [("fast", 0.5), ("slow", 1.25)]:
    FACTORS["ruler_" + tag] = (1.0, 25.0 / s / 25.0)
    FACTORS["stretch_" + tag] = (s, 1.0)
    FACTORS["paper_" + tag] = (s, s)
X0 = 116
READ = (
    "Read one simultaneous 12-lead ECG. Panels in order: I II III, aVR aVL aVF, V1 V2 V3, V4 V5 V6. "
    "Read speed and time scale from the sheet. Each calibration pulse is 1 mV and 200 ms. "
    "Estimate ventricular rate (bpm), QRS duration (ms), uncorrected QT (ms) and frontal QRS axis (degrees, -180 to 180)."
)


def text(a, s, where, k=0.75):
    cv2.putText(a, s, where, cv2.FONT_HERSHEY_SIMPLEX, k, 25, 2, cv2.LINE_AA)


def render(x, width_factor, speed_factor):
    """Gain 10 mm/mV, pitch 3 px/mm. The time axis spans the same 5000 samples in every variant."""
    span = 750 * width_factor
    a0 = np.arange(5000) * span / 5000
    ppsec = 75 * speed_factor
    sheets = []
    for j in range(4):
        a = np.full((1632, 1120), 255, np.uint8)
        text(
            a,
            ("%g mm/s     10 mm/mV     1 mV / 200 ms" % (25 * speed_factor)),
            (30, 45),
            0.92,
        )
        grid = a[66:1551, 5:1103]
        grid[::3, :] = 237
        grid[:, ::3] = 237
        grid[::15, :] = 207
        grid[:, 6::15] = 207
        for r in range(3):
            idx = 3 * j + r
            y = 315 + 495 * r
            text(a, LEADS[idx], (10, y - 56), 0.8)
            end = 44 + 0.2 * ppsec
            pts = np.rint(
                16
                * np.array(
                    [
                        [27, y],
                        [44, y],
                        [44, y - 30],
                        [end, y - 30],
                        [end, y],
                        [end + 12, y],
                    ]
                )
            ).astype("int32")
            cv2.polylines(a, [pts], False, 20, 2, cv2.LINE_8, shift=4)
            path = np.rint(16 * np.column_stack([X0 + a0, y - 30 * x[idx]])).astype(
                "int32"
            )
            cv2.polylines(a, [path], False, 22, 1, cv2.LINE_AA, shift=4)
        for sec in range(0, int(span / ppsec + 1e-9) + 1, 2):
            u = round(X0 + sec * ppsec)
            cv2.line(a, (u, 1553), (u, 1565), 25, 2)
            text(a, str(sec) + " s", (u - 15, 1596), 0.65)
        sheets.append(a)
    return sheets


def read_tool(sheets, w, v):
    """Known layout and calibration. Temporal units derived from the printed scale."""
    width = 750 * w
    out = []
    for a in sheets:
        for r in range(3):
            y = 315 + 495 * r
            ink = np.maximum(
                0.0,
                201.0 - a[y - 198 : y + 199, X0 : X0 + round(width) + 1].astype(float),
            )
            den = ink.sum(0)
            keep = np.where(den > 0)[0]
            if len(keep) < 10:
                return [None] * 4
            val = (np.arange(198, -199, -1) @ ink[:, keep]) / (30 * den[keep])
            out.append(np.interp(np.arange(5000) * width / 5000, keep, val))
    est = measure(np.stack(out))
    seconds = width / (75 * v)
    est = est * np.array([10 / seconds, seconds / 10, seconds / 10, 1.0])
    return [int(round(t)) if np.isfinite(t) else None for t in est]


def ink_hash(sheets):
    return hashlib.sha256(
        b"".join(a[66:1551, 100:].tobytes() for a in sheets)
    ).hexdigest()


def single(req, x, variant):
    w, v = FACTORS[variant]
    sheets = render(x, w, v)
    result = read_tool(sheets, w, v)
    pieces = [run.as_img(cv2.imencode(".png", a)[1].tobytes()) for a in sheets] + [
        run.txt(READ)
    ]

    def call(extra, gram, n):
        response = req([dict(role="user", content=pieces + extra)], gram, n)
        return dict(
            text=response["text"],
            stop=response["stop"],
            tokens=(response.get("usage") or {}).get("prompt_tokens"),
        )

    vision = call([run.txt(run.FINAL)], run.GRAM, 58)
    action = call([run.txt(run.CHOICE)], run.ACTION, 4)
    a = action["text"].strip() if action["stop"] == "stop" else ""
    extra = []
    if a in ["M", "B"]:
        extra.append(
            run.txt(
                "Image-based measurements, may be wrong. HR bpm, QRS ms, QT ms, axis degrees: "
                + json.dumps(result)
                + "."
            )
        )
    if a in ["B", "Z"]:
        ll = int(X0 + 0.3 * 750 * w)
        rr = int(X0 + 0.7 * 750 * w)
        extra += [
            run.txt(
                "Detail of lead II, middle 40 percent of the strip, same calibration."
            ),
            run.as_img(cv2.imencode(".png", sheets[0][612:1008, ll:rr])[1].tobytes()),
        ]
    agent = (
        call(extra + [run.txt(run.ANSWER + run.FINAL)], run.GRAM, 58)
        if extra
        else dict(text="", stop="failed_choice")
    )
    return dict(
        ink=ink_hash(sheets), vision=vision, action=action, agent=agent, tool=result
    )


def target(values, variant):
    """Expected values from a physical change of time coordinates."""
    w, v = FACTORS[variant]
    return np.asarray(values, dtype=float) * np.array([v / w, w / v, w / v, 1.0])
