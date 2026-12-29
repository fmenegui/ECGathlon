"""A unidade de extensão é um bloco. Nenhuma chave precisa de julgamento por LLM."""

import json
from pathlib import Path

LEADS = "I II III aVR aVL aVF V1 V2 V3 V4 V5 V6".split()
V = LEADS[6:]
CINC = [
    "NORM",
    "Acute MI",
    "Old MI",
    "STTC",
    "CD",
    "HYP",
    "PAC",
    "PVC",
    "AFIB/AFL",
    "TACHY",
    "BRADY",
]
COR = ["sem_iam", "iam_sem_omi", "omi"]
RITMOS = {"SR": "HABITUAL", "SBRAD": "BRADI", "STACH": "TAQUI", "SARRH": "ARRITMIA"}
SCP = {
    "ectopia": {"PAC": ["PAC"], "PVC": ["PVC"]},
    "conducao": {
        "BAV1": ["1AVB"],
        "BAV2_3": ["2AVB", "3AVB"],
        "BRD": ["CRBBB"],
        "BRDI": ["IRBBB"],
        "BRE": ["CLBBB"],
        "BREI": ["ILBBB"],
        "BDAS": ["LAFB"],
        "BDPI": ["LPFB"],
        "DIV": ["IVCD"],
        "WPW": ["WPW"],
    },
    "morfologia": {
        "Q": ["QWAVE"],
        "BAIXA_VOLT": ["LVOLT"],
        "ALTA_VOLT": ["HVOLT", "VCLVH"],
        "SAE": ["LAO/LAE"],
        "SAD": ["RAO/RAE"],
        "SVE": ["LVH"],
        "SVD": ["RVH"],
    },
    "repolarizacao": {
        "INFRADESNIVEL": ["STD_"],
        "SUPRADESNIVEL": ["STE_"],
        "T_INV": ["INVT"],
        "T_BAIXA": ["LOWT"],
        "ST_T_INESP": ["NDT", "NST_"],
        "QT_LONGO": ["LNGQT"],
    },
}
# Escalas de erro de engenharia. No limiar o crédito contínuo é 0,5.
TOL = dict(
    fc_bpm=5,
    rr_ms=50,
    p_ms=20,
    pr_ms=20,
    qrs_ms=16,
    qt_ms=24,
    qtcf_ms=24,
    eixo_p=15,
    eixo_qrs=15,
    eixo_t=20,
)
TIMES = list(TOL)[:7]
AXES = list(TOL)[7:]
WAVES = {}
for w, d in dict(P=0.05, Q=0.08, R=0.15, S=0.15, T=0.10, J=0.05).items():
    WAVES[w] = [w + "_" + l for l in LEADS]
    TOL.update({k: d for k in WAVES[w]})
TOL.update({"Qdur_" + l: 16 for l in LEADS})
CATS = dict(
    ritmo=["SINUSAL", "FA", "FLUTTER", "ESTIMULADO", "OUTRO"],
    sinusal=list(RITMOS.values()),
    eixo=["USUAL", "ESQUERDA", "DIREITA", "EXTREMO"],
    p=["NAO_PROLONGADA", "PROLONGADA"],
    pr=["CURTO", "USUAL", "LONGO", "NA"],
    qrs=["ESTREITO", "LARGO"],
    qtcf=["NAO_LONGO", "LONGO"],
    p_II=["NEGATIVA", "BAIXA", "POSITIVA"],
    t_V5=["NEGATIVA", "BAIXA", "POSITIVA"],
    transicao=V + ["SEM"],
)
DELTAS = ["R_" + a + "_" + b for a, b in zip(V, V[1:])]
CATS.update({k: ["SOBE", "ESTAVEL", "DESCE"] for k in DELTAS})
SETS = {k: list(vals) for k, vals in SCP.items()}
SETS["cinc"] = CINC
# Cada prova recebe o mesmo peso. Dentro da prova, cada bloco ativo recebe peso igual.
# Um bloco dá a média das métricas de seus campos com referência.
EVENTS = [
    ("Tempo", [("num", TIMES[:2]), ("num", TIMES[2:])]),
    (
        "Voltagem",
        [
            ("num", WAVES["P"]),
            ("num", WAVES["Q"]),
            ("num", WAVES["R"][:6] + WAVES["S"][:6]),
            ("num", WAVES["T"]),
        ],
    ),
    ("Ritmo", [("cat", ["ritmo"]), ("cat", ["sinusal"]), ("set", ["ectopia"])]),
    ("Eixo", [("num", ["eixo_qrs"]), ("cat", ["eixo"]), ("num", ["eixo_p", "eixo_t"])]),
    (
        "Progressão R",
        [
            ("num", WAVES["R"][6:] + WAVES["S"][6:]),
            ("cat", DELTAS),
            ("cat", ["transicao"]),
        ],
    ),
    (
        "P e QRS",
        [
            ("cat", ["p", "p_II", "pr", "qrs"]),
            ("num", ["Qdur_" + l for l in LEADS]),
            ("set", ["conducao"]),
            ("set", ["morfologia"]),
        ],
    ),
    (
        "ST e T",
        [("num", WAVES["J"]), ("cat", ["t_V5", "qtcf"]), ("set", ["repolarizacao"])],
    ),
    ("CinC 11", [("set", ["cinc"])]),
    ("IAM", [("trio", ["IAM"])]),
    ("OMI", [("trio", ["OMI"])]),
]
VIEWS = {"HQ": 0.5, "R": 1 / 6, "N": 1 / 6, "RN": 1 / 6}


def distance(a, b, k):
    return abs((a - b + 180) % 360 - 180) if k in AXES else abs(a - b)


def rows(p):
    return [
        json.loads(r)
        for r in Path(p).read_text(encoding="utf8").splitlines()
        if r.strip()
    ]


def write(p, x):
    Path(p).write_text(
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def lines(p, x):
    Path(p).write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            + "\n"
            for r in x
        ),
        encoding="utf8",
    )
