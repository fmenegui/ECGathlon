"""F2. Offline calibration of signed within-ECG responses."""
import base64
import hashlib
import json
import lzma
import math
import random
from pathlib import Path

import cv2
import numpy as np

from .. import paper
from . import optical, within

PROMPT = ("Read the simultaneous ECG panels in order I II III, aVR aVL aVF, "
          "V1 V2 V3, V4 V5 V6. Use the printed calibration. Return JSON only "
          "with qrs_ms (duration) and axis_deg (signed frontal QRS axis). "
          "Use null for an unknown value.")
DEV_SHA256 = "SWFQfZSr8IX9dHwEzgkNC8w/vD3TR323OAejfJFB1Uw="
VARIANTS = ("axis_minus", "axis_plus", "qrs_minus", "qrs_plus")
FORMATS = ("full", "zoom")
WINDOW = slice(1875, 3125)


def render(x, fmt):
    if fmt == "full":
        page = paper.make(x, "B")
        return [page[y:y+1632, a:a+1120].copy()
                for a in (0, 1120) for y in (0, 1632)], 0
    if fmt != "zoom":
        raise ValueError("Unknown layout")
    panels = []
    clipped = 0
    for i, lead in enumerate(within._strip(x)[:, WINDOW]):
        if i % 3 == 0:
            panel = np.full((1632, 1120), 255, np.uint8)
            paper.label(panel, "25 mm/s    5 mm/mV    2.5 s    simultaneous", (96, 30), .62)
            panels.append(panel)
        row = panel[48+528*(i%3):48+528*(i%3+1)]
        row[8::16, 80:1112] = 232
        row[:, 96:1112:16] = 232
        row[40::80, 80:1112] = 203
        row[:, 96:1112:80] = 203
        paper.label(row, paper.LEADS[i], (9, 284), .68)
        y = 280 - lead*80
        clipped += int(y.min() < 2 or y.max() > 525)
        xy = np.column_stack((96 + np.arange(1250)*.8, y))
        cv2.polylines(row, [np.rint(xy*16).astype(np.int32)], False, 22, 2, cv2.LINE_AA, 4)
    return panels, clipped


def recover_zoom(panels):
    if len(panels) != 4 or any(p.shape != (1632,1120) for p in panels):
        raise ValueError("Panel geometry")
    leads = []
    for p in panels:
        for start in (48, 576, 1104):
            ink = np.maximum(0, 201-p[start:start+528,96:1096].astype(float))
            den = ink.sum(0)
            j = np.flatnonzero(den)
            if len(j) < 900:
                return None
            mv = (280-np.arange(528)) @ ink[:,j] / (80*den[j])
            leads.append(np.interp(.8*np.arange(1250), j, mv))
    return np.stack(leads)


def measure(x, short):
    a = optical.measure(x, wide=True, short=short)
    return {k: float(v) if math.isfinite(v) else None
            for k,v in zip(("qrs_ms","axis_deg"), a[[1,3]])}


def response(case, field):
    domain = "axis" if field == "axis_deg" else "qrs"
    vals = [case[domain+s].get(field) for s in ("_plus","_minus")]
    if any(type(v) not in (float,int) or not math.isfinite(v) or
           not (-180 <= v <= 180 if domain == "axis" else v > 0) for v in vals):
        return None
    d = vals[0]-vals[1]
    return ((d+180)%360-180)/60 if domain == "axis" else d/32


def summarize(cases):
    if len(cases) != 10 or any(set(c) != set(VARIANTS) for c in cases):
        raise ValueError("Require ten complete attempt records, use {} for failed responses")
    out = {}
    joint = np.ones(10, bool)
    eligible = True
    for field in ("axis_deg", "qrs_ms"):
        r = np.array([response(c, field) for c in cases], float)
        ok = np.isfinite(r)
        forward = (r >= .5) & (r <= 1.5)
        joint &= forward
        reverse = int(((r >= -1.5) & (r <= -.5)).sum())
        avg = float(np.where(ok, r, 0).mean())
        out[field] = dict(mean=avg, valid=int(ok.sum()),
                          observed=float(r[ok].mean()) if ok.any() else None,
                          forward=int(forward.sum()), mirrored=reverse, negative=int((r < 0).sum()))
        eligible &= bool(ok.sum() >= 9 and .5 <= avg <= 1.5 and
                         forward.sum() >= 6 and forward.sum() > reverse)
    return dict(**out, joint=int(joint.sum()), qualifies=eligible)


def decide(optical_check, models):
    if optical_check.get("clipped_zoom_leads", 0):
        return "revisit"
    if len(models) != 2:
        return "pending"
    for fmt in FORMATS:
        if all(s[fmt]["qualifies"] for s in [optical_check, *models]):
            return fmt
    return "revisit"


def order():
    jobs = [(i,k,f) for i in range(10) for k in VARIANTS for f in FORMATS]
    random.Random(20270101).shuffle(jobs)
    return jobs


def score_offline(records):
    """One record per ordered attempt. Failed outputs count as missing."""
    data = {fmt:[{} for _ in range(10)] for fmt in FORMATS}
    for (i,k,fmt), row in zip(order(),records,strict=True):
        if not isinstance(row,dict) or set(row) != {"qrs_ms","axis_deg"}:
            row = {}
        data[fmt][i][k] = row
    return {k:summarize(v) for k,v in data.items()}


def plan(path):
    b = Path(path).read_bytes()
    if base64.b64encode(hashlib.sha256(b).digest()).decode() != DEV_SHA256:
        raise ValueError("Expected pinned Dev100 development file")
    xs = np.frombuffer(lzma.decompress(b), "<i2").reshape(100,12,5000)[:10]
    variants = [within.stimuli(x) for x in xs.cumsum(2).astype("float32")/1000]
    for i,k,f in order():
        panels, clipped = render(variants[i][k], f)
        yield i,k,f,[cv2.imencode(".png", p)[1].tobytes() for p in panels],clipped


def check(path):
    data = {f:[{} for _ in range(10)] for f in (*FORMATS,"crop")}
    clips = 0
    for i,k,f,images,n in plan(path):
        panels = [cv2.imdecode(np.frombuffer(b,np.uint8),0) for b in images]
        clips += n
        if f == "full":
            a,b,c,d = panels
            x = optical.recover(np.block([[a,c],[b,d]]))
            data["crop"][i][k] = measure(None if x is None else x[:,WINDOW], True)
        else:
            x = recover_zoom(panels)
        data[f][i][k] = measure(x, f=="zoom")
    return dict(clipped_zoom_leads=clips, **{k:summarize(v) for k,v in data.items()})


if __name__ == "__main__":
    import sys
    print(json.dumps(check(sys.argv[1]), indent=2, allow_nan=False))
