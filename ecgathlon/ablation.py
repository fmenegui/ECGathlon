"""Development-only ablation. Each request starts with an empty conversation."""
from .strict import PROMPT
from .paper import encode, make, resize

PROBES = {
    "HR": ("bpm", "ventricular rate in bpm"),
    "QRS": ("ms", "QRS duration in ms"),
    "QT": ("ms", "uncorrected QT duration in ms"),
    "QRSaxis": ("deg", "frontal QRS axis in degrees"),
    "R_V5": ("n", "lead V5 R amplitude in hundredths of a millivolt"),
}
CORE = ("HR", "QRS", "QT", "QRSaxis")
BLOCKS = {k: (k,) for k in PROBES}
BLOCKS.update(core=CORE, late=(*CORE[1:], "R_V5"))
LABELS = "I II III aVR aVL aVF V1 V2 V3 V4 V5 V6".split()
FULL = PROMPT.replace("R=<12>", " ".join(f"R_{k}=<n>" for k in LABELS)).replace(
    "Each <12>", "The R line uses one labeled integer or ? per lead. Each <12>")


def prompt(arm, age, sex, panels=False):
    prefix = f"Age {age} years, recorded sex {sex}.\n"
    if panels:
        prefix += "Panels in order: I II III, aVR aVL aVF, V1 V2 V3, V4 V5 V6.\n"
    if arm == "full":
        return prefix + FULL
    long = arm.startswith("long_")
    keys = BLOCKS[arm.removeprefix("long_")]
    spec = " ".join(f"{k}=<{PROBES[k][0]}>" for k in keys)
    if long:
        return (prefix + FULL + "\nOverride output length only. Return only the following "
                "fields on one line.\n" + spec)
    meanings = ". ".join(f"{k} means {PROBES[k][1]}" for k in keys)
    return (prefix + "Interpret the 12-lead ECG, 10 s per lead, 25 mm/s, 10 mm/mV. "
            + meanings + ". Replace placeholders with integers or ? if unknown. "
            "Return only this line without units or explanations.\n" + spec)


def images(signal, condition, blank=False):
    page = make(signal, "D" if blank else "B")
    if condition == "panels":
        return [encode(page[y:y+1632, x:x+1120])
                for x in (0, 1120) for y in (0, 1632)]
    if condition not in (0, 512, 2048):
        raise ValueError("Unknown resolution")
    return [encode(resize(page, condition))]


def token_probe():
    # Repeat byte-identical text with no image and each image layout.
    return "Return only the word OK."


def parse(arm, raw, finish, sex):
    """Development parser. Full output has a labeled R row instead of a vector."""
    import re
    from .strict import inspect
    if finish != "stop" or not isinstance(raw, str):
        return "incomplete", {}
    text = raw.strip()
    if text == "?":
        return "abstain", {}
    if arm == "full":
        lines = text.splitlines()
        if len(lines) != 10:
            return "lines", {}
        parts = lines[3].split(" ")
        if len(parts) != 12 or any(not p.startswith("R_"+k+"=")
                                   for k, p in zip(LABELS, parts)):
            return "lead", {}
        lines[3] = "R=" + " ".join(p.partition("=")[2] for p in parts)
        return inspect("\n".join(lines), "ECG", sex, finish)
    keys = BLOCKS[arm.removeprefix("long_")]
    names = dict(zip(PROBES, ("fc_bpm", "qrs_ms", "qt_ms", "eixo_qrs", "R_V5")))
    fields = text.split(" ")
    if len(fields) != len(keys):
        return "syntax", {}
    out = {}
    for k, field in zip(keys, fields):
        label, _, value = field.partition("=")
        if label != k or not re.fullmatch(r"\?|0|-?[1-9][0-9]{0,3}", value):
            return "syntax", {}
        if value == "?":
            continue
        n = int(value)
        if (k in CORE[:3] and n <= 0) or (k == "QRSaxis" and abs(n) > 180):
            return "range", {}
        out[names[k]] = n / 100 if k == "R_V5" else n
    return ("ok" if out else "abstain"), out
