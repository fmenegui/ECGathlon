"""The Dev100 prompts and isolated model calls, with no access to keys."""

import base64
import json

import cv2
import numpy as np

from .optical import measure, recover

READ = "Read this single simultaneous 12-lead ECG. Panels in order: I II III, aVR aVL aVF, V1 V2 V3, V4 V5 V6. Paper speed 25 mm/s, gain 10 mm/mV, 10 s per lead. Estimate ventricular rate (bpm), QRS duration (ms), uncorrected QT (ms) and frontal QRS axis (degrees, -180 to 180)."
FINAL = " Return JSON only, with integer fields hr_bpm, qrs_ms, qt_ms, axis_deg in this order. If unknown use null."
CHOICE = " Pick one local pixel tool. M measures all four values with an approximate algorithm, Z zooms lead II, B does both. Output M, Z, or B only."
ANSWER = " Use the tracing and the selected tool result. Correct tool errors if needed."
GRAM = r"""root ::= "{\"hr_bpm\":" num ",\"qrs_ms\":" num ",\"qt_ms\":" num ",\"axis_deg\":" axis "}"
num ::= "null" | [1-9] [0-9]? [0-9]?
axis ::= "null" | "-"? ("0" | [1-9] [0-9]? | "1" [0-7] [0-9] | "180")
"""
ACTION = "root ::= [MZB]\n"


def as_img(b):
    return dict(
        type="image_url",
        image_url=dict(url="data:image/png;base64," + base64.b64encode(b).decode()),
    )


def txt(t):
    return dict(type="text", text=t)


def content_from_tool(blobs, a):
    ims = [
        cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE) for b in blobs
    ]
    sheet = np.hstack([np.vstack(ims[:2]), np.vstack(ims[2:])])
    items = []
    if a in ("B", "M"):
        q = [int(round(x)) if np.isfinite(x) else None for x in measure(recover(sheet))]
        items.append(
            txt(
                "Image-based measurements, may be wrong. HR bpm, QRS ms, QT ms, axis degrees: "
                + json.dumps(q)
                + "."
            )
        )
    if a in ("B", "Z"):
        items += [
            txt("Detail of lead II, seconds 3 to 7, same calibration."),
            as_img(cv2.imencode(".png", sheet[636:1044, 396:796])[1].tobytes()),
        ]
    return items


def direct(req, imgs, variant=""):
    """One user message, no assistant context, no optical call and no choice prompt."""
    if len(imgs) != 4:
        raise ValueError("Exactly four panels required")
    parts = [as_img(b) for b in imgs] + [txt(READ + variant), txt(FINAL)]
    return req([dict(role="user", content=parts)], GRAM, 58)


def do_case(req, imgs, variant=""):
    common = [as_img(b) for b in imgs] + [txt(READ + variant)]
    u = lambda parts: dict(role="user", content=parts)
    v = req([u(common + [txt(FINAL)])], GRAM, 58)
    action = req([u(common + [txt(CHOICE)])], ACTION, 4)
    a = action["text"].strip()
    if action.get("stop") != "stop" or a not in {"M", "Z", "B"}:
        return dict(
            vision=v, action=action, agent={"text": "", "stop": "failed_choice"}
        )
    extra = content_from_tool(imgs, a)
    agent = req([u(common + extra + [txt(ANSWER + FINAL)])], GRAM, 58)
    return dict(vision=v, action=action, agent=agent)


def local_reader(port, model, seed=20261229, *, cache=True, audited=False):
    """Call an already running llama.cpp vision server on loopback only."""
    import time

    import requests

    if not isinstance(port, int) or not 0 < port < 65536:
        raise ValueError("Invalid local port")

    def request(messages, grammar, limit):
        payload = dict(
            model=model,
            messages=messages,
            temperature=0,
            seed=seed,
            cache_prompt=cache,
            grammar=grammar,
            max_tokens=limit,
            stream=False,
        )
        start = time.monotonic()
        with requests.Session() as client:
            client.trust_env = False
            r = client.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json=payload,
                timeout=(10, 220),
                allow_redirects=False,
            )
            if r.status_code != 200:
                if audited and r.status_code in (502, 503, 504):
                    raise requests.ConnectionError(
                        f"No completion, HTTP {r.status_code}"
                    )
                raise RuntimeError(f"Local model server returned HTTP {r.status_code}")
            if audited:
                raw = r.content.decode("utf-8", errors="replace")
                try:
                    data = r.json()
                    (choice,) = data["choices"]
                    text = choice["message"]["content"]
                    stop = choice["finish_reason"]
                    if not isinstance(text, str) or not isinstance(stop, str):
                        raise ValueError("Bad completion")
                    return dict(
                        text=text,
                        stop=stop,
                        raw=raw,
                        usage=data.get("usage"),
                        timings=data.get("timings"),
                        served=data.get("model"),
                        elapsed=round(time.monotonic() - start, 3),
                    )
                except (ValueError, KeyError, TypeError, IndexError):
                    return dict(text="", stop="malformed_envelope", raw=raw)
            data = r.json()
        choice = data["choices"][0]
        return dict(
            text=choice["message"].get("content") or "",
            stop=choice.get("finish_reason"),
            elapsed=round(time.monotonic() - start, 3),
            usage=data.get("usage"),
            timings=data.get("timings"),
        )

    return request
