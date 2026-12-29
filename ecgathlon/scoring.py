"""Primary 1.1 and legacy sensitivity. Matching the recorded set does not certify absence of disease."""

import numpy as np

from .placar import (
    accept,
    avg,
    blocks,
    coronary,
    ecgmetric,
    evaluate,
    qi,
    weights,
)
from .protocolo import CATS, EVENTS, SETS, TOL, VIEWS, rows

PATCH = [
    (name, [("recorded" if kind == "set" else kind, fs) for kind, fs in parts])
    for name, parts in EVENTS
]


AUDIT_PATCH = PATCH.copy()
# Diagnostic codes have very few reference-empty lists. Macro-F1 with coverage
# avoids giving half the event to that tiny stratum. Other checklists are separate.
PATCH[7] = ("CinC 11", [("set", ["cinc"])])


def agreement(y, p):
    if p is None:
        return 0.0
    if not y and not p:
        return 1.0
    return 2 * len(set(y) & set(p)) / (len(y) + len(p))


def recorded(fields, gold, pred, W, details):
    allscores = []
    for k in fields:
        active = [i for i, g in enumerate(gold) if k in g["alvo"]]
        if not active:
            continue
        keys = {term for i in active for term in gold[i]["alvo"][k]}
        valid = extra = unsupported = omitted = 0
        s = []
        strata = {}
        for flag in [True, False]:
            ids = [i for i in active if bool(gold[i]["alvo"][k]) == flag]
            if not ids:
                continue
            vec = []
            for i in ids:
                y = gold[i]["alvo"][k]
                a = pred[i].get(k)
                valid += int(a is not None)
                extra += len(set(a or []) - set(y))
                unsupported += len(set(a or []) - keys)
                omitted += len(set(y) - set(a or []))
                vec.append(agreement(y, a))
            b = W[:, ids]
            s.append(b @ np.array(vec) / b.sum(1))
            strata["positive" if flag else "empty"] = {
                "n": len(ids),
                "points": round(float(s[-1][0]) * 100, 5),
            }
        sc = avg(s)
        allscores.append(sc)
        # Independent descriptive macro F1 over supported positives and by-code burden.
        d = {}
        ecgmetric("set", [k], gold, pred, W[:1], d)
        details[k] = {
            **d[k],
            "n": len(active),
            "validos": valid,
            "strata": strata,
            "pontos": round(float(sc[0]) * 100, 5),
            "unmatched_predictions": extra,
            "unobserved_in_cohort": unsupported,
            "omitted": omitted,
        }
    return avg(allscores)


def ecg_scores(g, answers, W, events=PATCH[:8], detail=None):
    if detail is None:
        detail = {}
    ss = {}
    for name, parts in events:
        vv = [
            (
                recorded(fields, g, answers, W, detail)
                if kind == "recorded"
                else ecgmetric(kind, fields, g, answers, W, detail)
            )
            for kind, fields in parts
        ]
        ss[name] = avg(vv) if all(x is not None for x in vv) else None
    return ss


def validate(g, p):
    expected = {(r["id"], v) for r in g for v in VIEWS}
    if len(expected) != len(p) or {(q["id"], q["vista"]) for q in p} != expected:
        raise ValueError("Incomplete, duplicate or extraneous case/view pair")
    if len(g) != len({r["id"] for r in g}):
        raise ValueError("Repeated case")
    # All official labels are validated using the same representation as the predictions.
    if any(accept(r["alvo"], r["tarefa"]) != r["alvo"] for r in g):
        raise ValueError("Invalid reference")


def previous(g, p):
    return evaluate(g, p, B=0, events=AUDIT_PATCH, plugins={"recorded": recorded})[0][
        "placar"
    ]["indice"]


def official(g, p, B=2000, *, collect=None):
    validate(g, p)
    s, b = evaluate(
        g, p, B=B, events=PATCH, plugins={"recorded": recorded}, collect=collect
    )
    s["versao"] = "1.1-interpretation"
    s["method"] = (
        "Interpretation revision. CinC macro F1 x coverage, balanced checklist Dice, original numeric, category and coronary events"
    )
    for v in VIEWS:
        d = s["detalhes"][v]
        valid = sum(d[k]["validos"] for k in d if k in TOL or k in CATS or k in SETS)
        known = sum(d[k]["n"] for k in d if k in TOL or k in CATS or k in SETS)
        d["fraction_eligible_fields_returned"] = valid / known if known else None
    return s, b


def coronaries(g, p, B=2000):
    ids = {r["id"] for r in g}
    corpred = [r for r in p if r["id"] in ids]
    tr = blocks(g)
    gen = np.random.default_rng(1024)
    data = {}
    for m in ["all", "consistent", "IAMCSST", "IAMSSST", "A", "B"]:
        q = [
            x
            for x in tr
            if m == "all"
            or (m == "consistent" and all(r["consistente"] for r in x.values()))
            or m in [x["omi"]["janela"], x["omi"]["alta"]]
        ]
        if not q:
            continue
        W = weights(len(q), B, gen)
        vout = {}
        for v in VIEWS:
            z = {
                r["id"]: accept(r.get("resposta"), "COR")
                for r in corpred
                if r["vista"] == v
            }
            vout[v] = coronary(q, z, W, {})
        data[m] = {"n": len(q)}
        for k in ["IAM", "OMI"]:
            z = sum(vout[v][k] * VIEWS[v] for v in VIEWS)
            data[m][k] = qi(z)
            data[m][k + "_HQ"] = qi(vout["HQ"][k])
    return data


def read_gold():
    return rows("dados/novo/gabarito.jsonl") + rows("dados/cor_test/gabarito.jsonl")
