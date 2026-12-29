"""1.1 gray paper. The only source-dependent ink left when hide=True is allowed layout.
Each PTB/LUDB panel has 10 s. Both columns are simultaneous, 25 mm/s, 10 mm/mV.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .protocolo import LEADS

cv2.setNumThreads(1)
D = Path("dados")
W, H = 2240, 3264
XS = (96, 1216)
CELLS = {
    "A": ("adaptive", True),
    "B": ("fixed", True),
    "C": ("adaptive", False),
    "D": ("fixed", False),
    "E": ("center", True),
    "F": ("center", False),
}
GRID = {
    "HQ": (1, 0),
    "R": (4, 0),
    "N": (1, 26),
    "RN": (4, 26),
    "R2": (2, 0),
    "R8": (8, 0),
    "R2N": (2, 26),
    "R8N": (8, 26),
    "N52": (1, 52),
    "R2N52": (2, 52),
    "R4N52": (4, 52),
    "R8N52": (8, 52),
}


def load(split, identity):
    with np.load(D / split / "signals" / (identity + ".npz"), allow_pickle=False) as z:
        return z["signal"]


def seedof(s):
    return (
        int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "little") & 0x7FFFFFFF
    )


def geometry(x, mode):
    if mode not in ["fixed", "adaptive", "center"]:
        raise ValueError(mode)
    if x.shape != (12, 5000) or not np.isfinite(x).all() or abs(x).max() > 6:
        raise ValueError("outside physical bounds")
    layout = []
    for c in range(2):
        info = []
        for a in x[c * 6 : (1 + c) * 6]:
            up = max(12, int(np.ceil(float(a.max()) * 10)) + 4)
            dn = max(11, int(np.ceil(-float(a.min()) * 10)) + 4)
            info.append((up * 4, dn * 4))
        y = 48 + 4 * ((3168 - sum(up + dn + 4 for up, dn in info)) // 8)
        for j, (up, dn) in enumerate(info):
            st = 48 + j * 528
            if mode == "adaptive":
                z = y + up
                y += up + dn + 4
            elif mode == "fixed":
                z = st + 264
            else:
                z = st + 264 + 4 * round((up - dn) / 8)
            assert z - up >= 48 and z + dn <= 3216
            layout.append((XS[c], z, up, dn))
    return layout


def label(im, s, pos, scale=0.52):
    cv2.putText(im, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, 33, 1, cv2.LINE_AA)


@lru_cache(1)
def paper():
    a = np.full((H, W), 255, np.uint8)
    for off in (0, 1120):
        u = a[48:3216, off + 44 : off + 1096]
        u[::4, :] = 232
        u[:, ::4] = 232
        u[::20, :] = 203
        u[:, 12::20] = 203
        for j in range(11):
            label(a, str(j) + " s", (off + 88 + 100 * j, 3247), 0.44)
    label(
        a,
        "12 simultaneous leads    |    25 mm/s    |    10 mm/mV    |    500 Hz    |    10 s",
        (42, 31),
        0.75,
    )
    a.setflags(write=False)
    return a


def stamp(a, i, xx, z):
    label(a, LEADS[i], (xx - 94, z + 5), 0.47)
    cv2.polylines(
        a,
        [
            np.array(
                [
                    [xx - 48, z],
                    [xx - 40, z],
                    [xx - 40, z - 40],
                    [xx - 20, z - 40],
                    [xx - 20, z],
                    [xx - 10, z],
                ],
                np.int32,
            )
        ],
        False,
        20,
        2,
        cv2.LINE_8,
    )


def paths(x):
    p = np.empty((12, 5000, 2), np.int32)
    p[:, :, 0] = np.rint(np.arange(5000) * 16 / 5).astype(np.int32)
    p[:, :, 1] = np.rint(-640 * x).astype(np.int32)
    return p


def make(x, cell, pp=None):
    mode, show = CELLS[cell]
    geo = geometry(x, mode)
    a = paper().copy()
    if pp is None and show:
        pp = paths(x)
    for i, (xx, z, up, dn) in enumerate(geo):
        stamp(a, i, xx, z)
        if show:
            # Rasterize the exact same ink at integer translated positions.
            p = pp[i] + np.array([16 * xx, 16 * z], np.int32)
            cv2.polylines(a, [p], False, 22, 1, cv2.LINE_AA, shift=4)
    return a


def low(a, f):
    if f == 1:
        return a
    h, w = a.shape
    ph = (-h) % f
    pw = (-w) % f
    b = cv2.copyMakeBorder(a, 0, ph, 0, pw, cv2.BORDER_REPLICATE) if ph or pw else a
    b = cv2.resize(b, ((w + pw) // f, (h + ph) // f), interpolation=cv2.INTER_AREA)
    return cv2.resize(b, (w + pw, h + ph), interpolation=cv2.INTER_NEAREST)[:h, :w]


def noise(a, sigma, identity, rep=0):
    if sigma == 0:
        return a
    cv2.setRNGSeed(seedof("ECGathlon11|" + str(rep) + "|" + identity))
    m = np.empty(a.shape, np.int16)
    cv2.randn(m, 0, sigma)
    return cv2.add(a, m, dtype=cv2.CV_8U)


def degrade(a, k, identity, rep=0):
    f, sigma = GRID[k]
    return noise(low(a, f), sigma, identity, rep)


def resize(a, edge):
    if not edge or max(a.shape) <= edge:
        return a
    s = edge / max(a.shape)
    return cv2.resize(
        a, (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=cv2.INTER_AREA
    )


def render(split, identity, cell="B", view="HQ", edge=None):
    if split.startswith("cor_"):
        if cell != "B":
            raise ValueError("No adaptive counterfactual in coronary paper")
        a = cv2.imread(
            str(D / split / "hq" / (identity + ".png")), cv2.IMREAD_GRAYSCALE
        )
        if a is None:
            raise FileNotFoundError(identity)
    else:
        a = make(load(split, identity), cell)
    return resize(degrade(a, view, identity), edge)


def encode(a):
    return cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()
