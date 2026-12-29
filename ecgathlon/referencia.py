"""Conversão auditável para o contrato. Usa PTB-XL 1.0.3 e PTB-XL+ 1.0.1."""

import ast
import math

import pandas as pd

from .protocolo import AXES, CINC, LEADS, RITMOS, SCP, TIMES, TOL, WAVES, distance

ACUTE = {821, 822, 823, 827, 829, 902, 903, 904, 963, 964, 965, 966, 967, 968}
GLOBAL = dict(
    zip(
        TIMES + AXES,
        (
            "HR_Ventr_Global RR_Mean_Global P_Dur_Global PR_Int_Global QRS_Dur_Global QT_Int_Global QT_IntFridericia_Global P_AxisFront_Global QRS_AxisFront_Global T_AxisFront_Global"
        ).split(),
    )
)
for w in WAVES:
    for l in LEADS:
        GLOBAL[w + "_" + l] = ("ST" if w == "J" else w) + "_Amp_" + l
for l in LEADS:
    GLOBAL["Qdur_" + l] = "Q_Dur_" + l


def cinc(scp, classes, sl, acute):
    """Mesmos onze alvos do prepare_ptbxl_data.py de 2024."""
    a = bool(set(sl) & acute)
    out = set(classes) & {"NORM", "STTC", "CD", "HYP"}
    if a:
        out.add("Acute MI")
    elif "MI" in classes:
        out.add("Old MI")
    out.update(set(scp) & {"PAC", "PVC"})
    if {"AFIB", "AFLT"} & set(scp):
        out.add("AFIB/AFL")
    if {"STACH", "SVTAC", "PSVT"} & set(scp):
        out.add("TACHY")
    if "SBRAD" in scp:
        out.add("BRADY")
    return [k for k in CINC if k in out]


from .derived import categories


class PTB:
    def __init__(self, ptb, plus):
        self.meta = pd.read_csv(ptb / "ptbxl_database.csv", index_col="ecg_id")
        sc = pd.read_csv(ptb / "scp_statements.csv", index_col=0)
        self.classes = sc[sc.diagnostic == 1].diagnostic_class.dropna().to_dict()
        mp = pd.read_csv(plus / "labels/mapping/12slv23ToSNOMED.csv", index_col=0)
        self.acute = set(mp[mp.index.isin(ACUTE)].Acronym)
        self.sl = pd.read_csv(
            plus / "labels/12sl_statements.csv",
            index_col="ecg_id",
            usecols=["ecg_id", "statements"],
        ).statements
        keys = set(GLOBAL.values()) | {
            "ecg_id",
            "P_Found_Global",
            "R_AxisFrontal_Global",
            "QRS_AxisIndet_Global",
        }
        self.tables = [
            pd.read_csv(
                plus / ("features/" + s + "_features.csv"),
                index_col="ecg_id",
                usecols=lambda k: k in keys,
            ).rename(columns={"R_AxisFrontal_Global": "QRS_AxisFront_Global"})
            for s in ("12sl", "unig")
        ]

    def label(self, i):
        row = self.meta.loc[i]
        co = ast.literal_eval(row.scp_codes)
        codes = set(co)
        c = {self.classes[k] for k in co if k in self.classes}
        # O mapeamento oficial usa as siglas da tabela 12SL, inclusive códigos SCP com valor 0.
        st = ast.literal_eval(self.sl.loc[i]) if i in self.sl.index else []
        out = {"cinc": cinc(codes, c, st, self.acute)}
        for group, m in SCP.items():
            out[group] = [k for k, v in m.items() if codes & set(v)]
        rh = codes & (set(RITMOS) | {"AFIB", "AFLT", "PACE", "SVARR", "SVTAC", "PSVT"})
        if len(rh) == 1:
            k = next(iter(rh))
            if k in RITMOS:
                out.update(ritmo="SINUSAL", sinusal=RITMOS[k])
            else:
                out["ritmo"] = {
                    "AFIB": "FA",
                    "AFLT": "FLUTTER",
                    "PACE": "ESTIMULADO",
                }.get(k, "OUTRO")
        if out.get("ritmo") in ("FA", "FLUTTER") or "3AVB" in codes:
            out["pr"] = "NA"
        if not all(i in t.index for t in self.tables):
            return out, {}
        a, b = (t.loc[i] for t in self.tables)
        valid_p = (
            out.get("ritmo") == "SINUSAL" and a.P_Found_Global == b.P_Found_Global == 1
        )
        left, right = {}, {}
        for key, col in GLOBAL.items():
            x, y = float(a[col]), float(b[col])
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            if (
                key.startswith("P_") or key in ("p_ms", "pr_ms", "eixo_p")
            ) and not valid_p:
                continue
            if key == "pr_ms" and "pr" in out:
                continue
            if key == "eixo_qrs" and b.QRS_AxisIndet_Global != 0:
                continue
            if key == "qtcf_ms" and out.get("ritmo") != "SINUSAL":
                continue
            if key in AXES:
                if max(abs(x), abs(y)) > 360:
                    continue
                x, y = (x + 180) % 360 - 180, (y + 180) % 360 - 180
            if key in TIMES and min(x, y) <= 0:
                continue
            if (key.startswith("R_") and min(x, y) < 0) or (
                key.startswith("S_") and max(x, y) > 0
            ):
                continue
            if key.startswith("Qdur_") and min(x, y) <= 0:
                continue
            if distance(x, y, key) > TOL[key] + 1e-8:
                continue
            left[key], right[key] = x, y
            mean = x + ((y - x + 180) % 360 - 180) / 2 if key in AXES else (x + y) / 2
            out[key] = round((mean + 180) % 360 - 180 if key in AXES else mean, 5)
        sex = "F" if row.sex else "M"
        u, v = categories(left, sex), categories(right, sex)
        out.update({k: x for k, x in u.items() if v.get(k) == x})
        return out, {k: [left[k], right[k]] for k in left}
