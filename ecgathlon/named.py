"""Secondary prompt, keeping the target set, semantics and unknown symbol unchanged."""

from . import protocol as positional
from .protocol import SETLEN

HEAD = "HR RR Pdur PR QRS QT QTcF Paxis QRSaxis Taxis".split()
LEADS = "P Q R S T J Qdur".split()
RHYTHM = ["Rhythm", "Subtype"]
LISTS = "Ectopy Conduction Morphology STT Diagnosis".split()
CORONARY = ["NoMI", "MI", "OMI"]
PROMPT = """Read this 12-lead ECG. 10 s per channel, 25 mm/s, 10 mm/mV. Write 10 lines of labeled values. No line numbers. Use integers. Use ? for unknown.
HR= ventricular bpm, RR= Pdur= PR= QRS= QT= QTcF= durations in ms with Fridericia correction for QTcF, Paxis= QRSaxis= Taxis= degrees. Separate fields with a space.
Then P= Q= R= S= T= J= signed amplitudes in 0.01 mV and Qdur= Q duration in ms. Each label starts its own line followed by 12 space-separated values ordered I II III aVR aVL aVF V1 V2 V3 V4 V5 V6. A single ? after the label means unavailable.
Rhythm= (S sinus, A AF, F flutter, P paced, O other) Subtype= (N usual, B brady, T tachy, I irregular).
Final line has five labeled binary strings, space-separated. 1 present 0 absent.
Ectopy= PAC PVC
Conduction= AVB1 AVB2/3 RBBB iRBBB LBBB iLBBB LAFB LPFB IVCD WPW
Morphology= pathologicQ lowVoltage highVoltage LAE RAE LVH RVH
STT= STdepression STelevation Tinverted Tlow nonspecificSTT longQT
Diagnosis= normal acuteMI oldMI STTC conduction hypertrophy PAC PVC AF/flutter tachy brady."""
CARD = """Read the 12-lead ECG, 3x4 plus long II. Estimate relative likelihoods. NoMI= no acute myocardial infarction. MI= acute infarction without acute occlusion. OMI= acute infarction with acute coronary occlusion. Give three labeled nonnegative integer weights separated by spaces, summing to 100. They will be normalized. Use ? if uncertain."""


def grammar(cor):
    sep = ' " " '

    def fmt(labels, types):
        return sep.join(f'"{k}=" ' + t for k, t in zip(labels, types))

    if cor:
        return (
            'root ::= "?" | ' + fmt(CORONARY, ["w"] * 3) + "\nw ::= [0-9] [0-9]? [0-9]?"
        )
    binary = ['("?" | ' + " ".join(["[01]"] * n) + ")" for n in SETLEN]
    groups = [
        fmt(HEAD, ["n"] * 10),
        *[fmt([k], ["lead"]) for k in LEADS],
        fmt(RHYTHM, ["[SAFPO?]", "[NBTI?]"]),
        fmt(LISTS, binary),
    ]
    return (
        "root ::= "
        + r' "\n" '.join(groups)
        + "\n"
        + positional.grammar(False).split("\n", 1)[1]
    )


def compact(s, cor):
    def take(text, fields):
        bits = text.split()
        if len(bits) != len(fields):
            raise ValueError("wrong field count")
        result = []
        for k, v in zip(fields, bits):
            if not v.startswith(k + "=") or not v[len(k) + 1 :]:
                raise ValueError("label missing")
            result.append(v[len(k) + 1 :])
        return " ".join(result)

    if s.strip() == "?":
        return "?"
    try:
        if cor:
            return take(s.strip(), CORONARY)
        lines = s.strip().splitlines()
        if len(lines) != 10:
            return ""
        vals = [take(lines[0], HEAD)]
        for name, line in zip(LEADS, lines[1:8]):
            if not line.startswith(name + "="):
                return ""
            vals.append(line[len(name) + 1 :])
        vals.extend([take(lines[8], RHYTHM), take(lines[9], LISTS)])
        return "\n".join(vals)
    except ValueError:
        return ""


def parse(s, row):
    return positional.parse(compact(s, row["tarefa"] == "COR"), row)
