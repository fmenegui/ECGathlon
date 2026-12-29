"""Full task vector, one independent image per call. Loopback, no provider."""

import re

from .derived import categories
from .placar import accept
from .protocolo import CATS, COR, SETS, TOL

NUMS = list(TOL)
SETLEN = [len(a) for a in SETS.values()]
assert len(NUMS) == 94 and SETLEN == [2, 10, 7, 6, 11]
# An unavailable whole lead group is permitted to save tokens. Every missing value
# is scored as an omitted field. No reference-dependent mask enters the prompt.
PROMPT = """Read this 12-lead ECG. 10 s per channel, 25 mm/s, 10 mm/mV. Return 10 lines, integers separated by spaces. Use ? for unknown.
1: ventricular bpm, RR, P duration, PR, QRS, QT, QTc Fridericia (ms), P/QRS/T axes (degrees).
2-8: one line each for P,Q,R,S,T,J signed amplitudes in 0.01 mV then Q duration in ms. 12 numbers per line ordered I II III aVR aVL aVF V1 V2 V3 V4 V5 V6. A line with ? means unavailable.
9: rhythm (S sinus, A AF, F flutter, P paced, O other), sinus subtype (N usual, B brady, T tachy, I irregular).
10: five space-separated binary strings. 1 present 0 absent. Groups in order:
PAC PVC
AVB1 AVB2/3 RBBB iRBBB LBBB iLBBB LAFB LPFB IVCD WPW
pathologicQ lowVoltage highVoltage LAE RAE LVH RVH
STdepression STelevation Tinverted Tlow nonspecificSTT longQT
normal acuteMI oldMI STTC conduction hypertrophy PAC PVC AF/flutter tachy brady."""
CARD = """Read the 12-lead ECG, 3x4 plus long II. Estimate relative likelihoods in order: no acute myocardial infarction, acute infarction without acute occlusion, acute infarction with acute coronary occlusion. Give three nonnegative integer weights separated by spaces, summing to 100. They will be normalized. Use ? if uncertain."""


def grammar(cor):
    if cor:
        return 'root ::= "?" | w " " w " " w\nw ::= [0-9] [0-9]? [0-9]?'
    sep = ' " " '
    lines_g = [
        sep.join(["n"] * 10),
        *["lead"] * 7,
        '[SAFPO?] " " [NBTI?]',
        sep.join(['("?" | ' + " ".join(["[01]"] * n) + ")" for n in SETLEN]),
    ]
    return (
        "root ::= "
        + r' "\n" '.join(lines_g)
        + '\nlead ::= "?" | '
        + sep.join(["n"] * 12)
        + '\nn ::= "?" | "-"? [0-9] [0-9]? [0-9]? [0-9]?'
    )


def parse(s, row):
    if row["tarefa"] == "COR":
        w = s.strip().split()
        if (
            len(w) != 3
            or not all(re.fullmatch("[0-9]{1,3}", k) for k in w)
            or not sum(map(int, w))
        ):
            return {}
        return accept(dict(zip(COR, [int(k) / sum(map(int, w)) for k in w])), "COR")
    z = s.strip().splitlines()
    if len(z) != 10:
        return {}
    x = {}
    nums = z[0].split()
    if len(nums) != 10:
        return {}
    for t in z[1:8]:
        v = t.split()
        if v == ["?"]:
            v = ["?"] * 12
        if len(v) != 12:
            return {}
        nums += v
    for k, b in zip(NUMS, nums):
        if re.fullmatch(r"-?[0-9]{1,4}", b):
            x[k] = int(b) / (100 if k[0] in "PQRSTJ" and k[1] == "_" else 1)
    x = accept(x, "ECG")
    h = z[8].split()
    if len(h) == 2:
        if h[0] in list("SAFPO"):
            x["ritmo"] = CATS["ritmo"]["SAFPO".index(h[0])]
        if h[0] == "S" and h[1] in list("NBTI"):
            x["sinusal"] = CATS["sinusal"]["NBTI".index(h[1])]
    bits = z[9].split()
    if len(bits) == 5:
        for (k, options), v in zip(SETS.items(), bits):
            if len(v) == len(options) and set(v) <= set("01"):
                x[k] = [c for c, bit in zip(options, v) if bit == "1"]
    x.update(categories(x, row["sexo"]))
    if x.get("ritmo") in ("FA", "FLUTTER"):
        x.pop("pr_ms", None)
        x["pr"] = "NA"
    return accept(x, "ECG")
