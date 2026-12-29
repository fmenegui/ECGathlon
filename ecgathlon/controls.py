"""Image-based supervised and metadata controls, fit on a separate labeled training panel."""

import warnings

import cv2
import numpy as np
from scipy.signal import resample_poly
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .atributos import cor, ecg
from .paper import XS
from .protocolo import AXES, CATS, COR, SETS, TIMES, TOL, VIEWS
from .referencia import categories

SYSTEMS = {
    "MLP-HQ": "mlp",
    "MLP-4": "mlp",
    "ExtraTrees": "trees",
    "AgeSex": "trees",
    "Constant": "constant",
}


class Targets:
    def __init__(self, g):
        self.info = []
        cols = []
        for k in TOL:
            x = np.array([r.get(k, np.nan) for r in g])
            if not np.isfinite(x).any():
                continue
            if k in AXES:
                self.info.append((k, len(cols), None, None))
                cols.extend(
                    [
                        np.nan_to_num(np.cos(np.deg2rad(x))),
                        np.nan_to_num(np.sin(np.deg2rad(x))),
                    ]
                )
            else:
                mu = np.nanmean(x)
                sd = max(np.nanstd(x), TOL[k] * 0.5)
                self.info.append((k, len(cols), mu, sd))
                cols.append(0.4 * np.clip(np.nan_to_num((x - mu) / sd), -4, 4))
        self.cl = {}
        for k in ["ritmo", "sinusal", *SETS]:
            names = (CATS if k in CATS else SETS)[k]
            col = np.array(
                [
                    [float(v == r[k] if k in CATS else v in r[k]) for v in names]
                    if k in r
                    else [np.nan] * len(names)
                    for r in g
                ]
            )
            if not np.isfinite(col).any():
                raise ValueError(f"Training panel lacks {k} references")
            m = np.nanmean(col, axis=0)
            self.cl[k] = len(cols), names, m
            cols.extend(2 * np.nan_to_num(col - m).T)
        self.y = np.stack(cols, axis=1)

    def decode(self, p, x, physical):
        d = {}
        for k, j, mu, sd in self.info:
            v = (
                np.rad2deg(np.arctan2(p[j + 1], p[j]))
                if mu is None
                else p[j] * sd / 0.4 + mu
            )
            if k.startswith("R_") or k.startswith("Qdur_"):
                v = max(0, v)
            if k.startswith(("S_", "Q_")):
                v = min(v, 0)
            if k in TIMES:
                v = max(1, v)
            d[k] = round(float(v), 5)
        if physical and 28 <= x[3] <= 200:
            d.update(fc_bpm=round(float(x[3]), 3), rr_ms=round(float(60000 / x[3]), 3))
        for k, (j, names, m) in self.cl.items():
            scores = m + p[j : j + len(m)] / 2
            if k in SETS:
                d[k] = [v for v, s in zip(names, scores) if s >= 0.35]
            else:
                d[k] = names[int(scores.argmax())]
        if d["ritmo"] != "SINUSAL":
            d.pop("sinusal", None)
        d.update(categories(d, "F" if physical and x[1] else "M"))
        if d["ritmo"] in ("FA", "FLUTTER"):
            d["pr"] = "NA"
        return d


def fit(x, y, kind="trees", seed=512):
    if kind == "constant":
        m = y.mean(axis=0)
        return lambda v: np.tile(m, (len(v), 1))
    norm = StandardScaler().fit(x)

    def transform(a):
        return np.clip(norm.transform(a), -5, 5)

    if kind == "trees":
        net = ExtraTreesRegressor(
            n_estimators=140,
            max_features=0.45,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        )
    elif kind == "mlp":
        net = MLPRegressor(
            hidden_layer_sizes=(96, 48),
            activation="relu",
            batch_size=len(x),
            random_state=seed,
            learning_rate_init=0.003,
            alpha=0.15,
            max_iter=160,
            n_iter_no_change=200,
            shuffle=False,
        )
    else:
        raise ValueError(kind)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        net.fit(transform(x), y)
    return lambda a: net.predict(transform(a))


def decode(code, yp, x, physical=False, bio=False):
    out = []
    for v, f in zip(yp, x):
        q = code.decode(v, f, physical)
        if bio:
            q.update(categories(q, "F" if f[1] else "M"))
            if q["ritmo"] in ["FA", "FLUTTER"]:
                q["pr"] = "NA"
        if q.get("pr") == "NA":
            q.pop("pr_ms", None)
        out.append(q)
    return out


def get_pulses(a):
    pos = []
    for xx in XS:
        strip = a[48:3216, xx - 17 : xx - 12]
        z = np.flatnonzero((strip < 70).all(1)) + 48
        groups = np.split(z, np.flatnonzero(np.diff(z) > 1) + 1)
        if len(groups) != 6:
            raise ValueError("pulse detection failed")
        markers = np.array([int(np.median(g)) for g in groups])
        pos.extend(np.diff(np.r_[0, markers]))
    return np.array(pos, dtype="f")


def blind(a):
    # Direct downsizing of whole unregistered sheet + vertical profiles.
    thumb = cv2.resize(a, (28, 96), interpolation=cv2.INTER_AREA).astype("f")
    vertical = cv2.resize(a, (2, 544), interpolation=cv2.INTER_AREA).astype("f")
    return np.r_[vertical.ravel(), thumb.ravel()]


def readout(a, task, threshold=138):
    if task == "COR":
        spec = [(150, z, 392, 421) for z in [600, 1520, 2440, 3360]]
        n, scale = 2500, 100
    else:
        spec = [(u, 48 + 264 + 528 * k, 264, 264) for u in XS for k in range(6)]
        n, scale = 1000, 40
    ans = []
    for xx, z, h1, h2 in spec:
        # Fixed registration only. No per-image vertical positions are passed.
        piece = a[z - h1 : z + h2, xx : xx + n]
        y, x = np.nonzero(piece < threshold)
        k = (threshold - piece[y, x].astype("d")) ** 2
        weight = np.bincount(x, k, minlength=n)
        positive = weight >= 100
        if positive.any():
            num = np.bincount(x, k * (h1 - y - 0.5), minlength=n)
            u = np.interp(
                np.arange(n),
                np.flatnonzero(positive),
                num[positive] / (weight[positive] * scale),
            )
        else:
            u = np.zeros(n)
        ans.append(u)
    return np.asarray(ans)


def digi(a, r, th=138):
    y = readout(a, r["tarefa"], th)
    bio = [r["idade"], float(r["sexo"] == "F")]
    if r["tarefa"] == "COR":
        return np.r_[bio, cor(y)].astype("f")
    return np.r_[bio, ecg(resample_poly(y, 2, 1, axis=-1))].astype("f")


def build(training, name, *, seed=512, edge=0, no_metadata=False):
    """Return a pixel reader. Supply a separate labeled Dataset, never the evaluation key."""
    if name not in SYSTEMS or edge not in (0, 512, 1024, 2048):
        raise ValueError("Unknown control or training resolution")
    if no_metadata and name == "AgeSex":
        raise ValueError("AgeSex requires metadata")
    use_pixels = name not in ("AgeSex", "Constant")
    views = list(VIEWS) if name == "MLP-4" else ["HQ"]
    gold = {r["id"]: r["alvo"] for r in training.gold()}

    def features(req):
        age, sex = (0, "M") if no_metadata else (req.age, req.sex)
        if not use_pixels:
            return np.array([age, float(sex == "F")])
        im = cv2.imdecode(np.frombuffer(req.png, np.uint8), cv2.IMREAD_GRAYSCALE)
        shape = (3264, 2240) if req.task == "ECG" else (3900, 2800)
        if im.shape != shape:
            im = cv2.resize(im, shape[::-1], interpolation=cv2.INTER_LINEAR)
        return digi(im, dict(tarefa=req.task, idade=age, sexo=sex))

    estimators = {}
    for task in ("ECG", "COR"):
        subset = [a for a in training.items if a["task"] == task]
        if not subset:
            continue
        labels = [gold[a["id"]] for a in subset]
        code = Targets(labels) if task == "ECG" else None
        y = (
            code.y
            if code
            else np.array([[target[k] for k in COR] for target in labels])
        )
        x = np.stack(
            [features(training.request(a, v, edge)) for a in subset for v in views]
        )
        estimators[task] = (
            code,
            fit(x, np.repeat(y, len(views), axis=0), SYSTEMS[name], seed),
        )

    def predict(request):
        if request.task not in estimators:
            raise ValueError("No training examples for this task")
        code, estimator = estimators[request.task]
        x = features(request)[None, :]
        y = estimator(x)
        if code:
            return decode(code, y, x, physical=use_pixels, bio=name == "AgeSex")[0]
        prob = np.clip(y[0], 0, 1) + 1e-6
        return dict(zip(COR, (prob / prob.sum()).tolist()))

    return predict
