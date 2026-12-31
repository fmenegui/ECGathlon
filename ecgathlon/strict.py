"""Named v2. Validate the entire message before invoking the 1.1 field mapping."""

import re
from collections import Counter

from . import named
from .protocol import SETLEN
from .protocolo import WAVES

LIMITS = {"COR": 64, "ECG": 1024}
PROMPT = """Interpret only the supplied 12-lead tracing (10 s per channel, 25 mm/s, 10 mm/mV).
OUTPUT
Return exactly ten plain-text lines in the template order. Replace placeholders in angle brackets. No explanation, units, numbering, Markdown or spaces around '='. Separate fields and lead values with one space. Use ? for an unknown value or group. Return just ? to abstain from the whole task.
MEASUREMENTS
Use integers of at most four digits without leading zeros. HR is ventricular rate in bpm. RR, P duration, PR, QRS duration, QT and Fridericia QTc are positive milliseconds. QTcF = QT / (RR in seconds)^(1/3). Axes are degrees from -180 to 180. For AF or flutter use PR=?.
Each <12> is exactly twelve values in order I II III aVR aVL aVF V1 V2 V3 V4 V5 V6, or a single ? for an unavailable row. P Q R S T J are signed amplitudes in hundredths of a millivolt, relative to baseline. Qdur is nonnegative Q duration in milliseconds.
RHYTHM
S sinus, A atrial fibrillation, F flutter, P paced, O other. For sinus only, subtype N usual, B bradycardia, T tachycardia, I irregular. Otherwise Subtype=?.
FLAGS
One uninterrupted binary string per group, 1 present and 0 absent. Use ? for an unknown group. Bit order follows each list.
Ectopy (2) PAC PVC
Conduction (10) AVB1 AVB2/3 RBBB iRBBB LBBB iLBBB LAFB LPFB IVCD WPW
Morphology (7) pathologicQ lowVoltage highVoltage LAE RAE LVH RVH
STT (6) STdepression STelevation Tinverted Tlow nonspecificSTT longQT
Diagnosis (11) normal acuteMI oldMI STTC conduction hypertrophy PAC PVC AF/flutter tachy brady
TEMPLATE
HR=<bpm> RR=<ms> Pdur=<ms> PR=<ms> QRS=<ms> QT=<ms> QTcF=<ms> Paxis=<deg> QRSaxis=<deg> Taxis=<deg>
P=<12>
Q=<12>
R=<12>
S=<12>
T=<12>
J=<12>
Qdur=<12>
Rhythm=<code> Subtype=<code>
Ectopy=<2> Conduction=<10> Morphology=<7> STT=<6> Diagnosis=<11>"""
CARD = """Read the supplied 12-lead ECG (3x4 with long II). Estimate three mutually exclusive weights.
NoMI means no acute myocardial infarction.
MI means acute myocardial infarction without acute coronary occlusion.
OMI means acute myocardial infarction with acute coronary occlusion.
Use three integers from 0 to 100 summing to exactly 100. Replace each <n> below. Return one line only, no explanation, Markdown, units or percent signs. Return just ? to abstain.
NoMI=<n> MI=<n> OMI=<n>"""


def grammar(cor):
    if cor:
        return ('root ::= "?" | "NoMI=" w " MI=" w " OMI=" w\n'
                'w ::= "0" | [1-9] [0-9]? | "100"\n')
    header = ' " " '.join(
        f'"{k}=" ' + ("pos" if i < 7 else "axis")
        for i, k in enumerate(named.HEAD)
    )
    flags = ' " " '.join(
        f'"{k}=" ("?" | ' + " ".join(["[01]"] * n) + ")"
        for k, n in zip(named.LISTS, SETLEN)
    )
    lines = [header, *[f'"{k}=" amps' for k in named.LEADS[:-1]],
             '"Qdur=" durations',
             '("Rhythm=S Subtype=" [NBTI?] | "Rhythm=" [AFPO?] " Subtype=?")',
             flags]
    return ("root ::= " + r'"?" | ' + r' "\n" '.join(lines)
            + '\namps ::= "?" | ' + ' " " '.join(["amp"] * 12)
            + '\ndurations ::= "?" | ' + ' " " '.join(["duration"] * 12)
            + '\n' + r"""digits ::= [1-9] [0-9]? [0-9]? [0-9]?
pos ::= "?" | digits
duration ::= "0" | pos
amp ::= "?" | "0" | "-"? digits
axis ::= "?" | "0" | "-"? ([1-9] [0-9]? | "1" [0-7] [0-9] | "180")
""")


def inspect(raw, task, sex, finish):
    """Return a diagnostic and canonical answer. Invalid attempts retain no fields."""
    if finish == "length":
        return "truncated", {}
    if finish != "stop":
        return "incomplete", {}
    if not isinstance(raw, str) or not raw.strip():
        return "empty", {}
    s = raw.strip()
    if s == "?":
        return "abstain", {}
    status = "ok"
    if task == "COR":
        m = re.fullmatch(r"NoMI=(0|[1-9][0-9]?|100) MI=(0|[1-9][0-9]?|100) OMI=(0|[1-9][0-9]?|100)", s)
        if not m:
            return "syntax", {}
        total = sum(map(int, m.groups()))
        if not total:
            return "zero_sum", {}
        if total != 100:
            status = "normalized_sum"
    elif task == "ECG":
        lines = s.split("\n")
        if len(lines) != 10:
            return "lines", {}
        def labeled(keys, values):
            return " ".join(k + "=" + v for k, v in zip(keys, values))

        pos = r"(?:[1-9][0-9]{0,3}|\?)"
        axis = r"(?:0|-?(?:[1-9][0-9]?|1[0-7][0-9]|180)|\?)"
        if not re.fullmatch(labeled(named.HEAD, [pos]*7 + [axis]*3), lines[0]):
            return "measurements", {}
        for k, line in zip(named.LEADS, lines[1:8]):
            n = r"(?:0|[1-9][0-9]{0,3}|\?)" if k == "Qdur" else r"(?:0|-?[1-9][0-9]{0,3}|\?)"
            if not re.fullmatch(k + r"=(?:\?|" + " ".join([n]*12) + ")", line):
                return "lead", {}
        if not re.fullmatch(r"Rhythm=(?:S Subtype=[NBTI?]|[AFPO?] Subtype=\?)", lines[8]):
            return "rhythm", {}
        if lines[8].startswith(("Rhythm=A ", "Rhythm=F ")) and lines[0].split()[3] != "PR=?":
            status = "pr_ignored"
        bits = [rf"(?:[01]{{{n}}}|\?)" for n in SETLEN]
        if not re.fullmatch(labeled(named.LISTS, bits), lines[9]):
            return "flags", {}
    else:
        raise ValueError("Unknown task")
    result = named.parse(s, dict(tarefa=task, sexo=sex))
    return (status if result else "abstain"), result


def parse(s, row):
    return inspect(s, row["tarefa"], row["sexo"], "stop")[1]


def audit(records):
    counts = Counter(r["status"] for r in records)
    answered = counts["ok"] + counts["normalized_sum"] + counts["pr_ignored"]
    valid = answered + counts["abstain"]
    invalid = len(records) - valid
    return dict(total=len(records), counts=dict(counts), invalid=invalid,
                uniform_amplitudes=sum(r["uniform_amplitudes"] for r in records),
                valid_fraction=valid / len(records) if records else None,
                answered_fraction=answered / len(records) if records else None,
                passed=bool(answered) and invalid == 0)


def uniform_amplitudes(prediction):
    """Flag 72 identical measurements for review without altering the score."""
    values = [prediction[k] for keys in WAVES.values() for k in keys if k in prediction]
    return len(values) == 72 and len(set(values)) == 1
