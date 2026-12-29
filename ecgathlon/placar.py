"""Avaliador determinístico. Use os mesmos pesos aleatórios para todos os sistemas."""

import json
import math
from collections import defaultdict

import numpy as np

from .protocolo import AXES, CATS, COR, EVENTS, SETS, TIMES, TOL, VIEWS, distance


def number(x):
    return type(x) in (float, int) and abs(x) <= 1e8 and math.isfinite(x)


def accept(x, kind):
    if not isinstance(x, dict) or x.get("abster") is True:
        return {}
    if kind == "COR":
        if not all(number(x.get(k)) and 0 <= x[k] <= 1 for k in COR):
            return {}
        if abs(sum(x[k] for k in COR) - 1) > 1e-4:
            return {}
        return {k: x[k] for k in COR}
    keep = {}
    for k, a in x.items():
        if (
            k in TOL
            and number(a)
            and (k not in AXES or -180 <= a <= 180)
            and (k not in TIMES or a > 0)
        ):
            keep[k] = a
        if k in CATS and a in CATS[k]:
            keep[k] = a
        if (
            k in SETS
            and type(a) == list
            and all(isinstance(i, str) and i in SETS[k] for i in a)
            and len(a) == len(set(a))
        ):
            keep[k] = a
    return keep


def index(preds, gold):
    ids = {r["id"]: r["tarefa"] for r in gold}
    if len(ids) != len(gold):
        raise ValueError("ID repetido na referência")
    result = {}
    for r in preds:
        key = r["id"], r["vista"]
        if key in result or key[0] not in ids or key[1] not in VIEWS:
            raise ValueError("ID ou condição inválidos ou repetidos " + str(key))
        result[key] = accept(r.get("resposta"), ids[key[0]])
    return result


def weights(n, B, rng):
    # Bootstrap bayesiano. Evita apagar classes com poucos exemplos.
    return np.vstack((np.ones(n), rng.exponential(size=(B, n))))


def avg(xs):
    xs = [x for x in xs if x is not None]
    return np.mean(xs, axis=0) if xs else None


def qi(x):
    if x is None:
        return None
    return [
        round(float(v) * 100, 5)
        for v in ([x[0], *np.quantile(x[1:], [0.025, 0.975])] if len(x) > 1 else [x[0]])
    ]


def win(x, y):
    return 1.0 if x > y + 1e-10 else 0.0 if x < y - 1e-10 else 0.5


def ecgmetric(kind, fields, gold, pred, W, details):
    g = [r["alvo"] for r in gold]
    if not g:
        return None
    scores = []
    for k in fields:
        active = np.array([k in r for r in g])
        if not active.any():
            continue
        y = [r.get(k) for r in g]
        z = [r.get(k) for r in pred]
        valid = np.array([v is not None for v in z]) & active
        n = int(active.sum())
        info = details[k] = dict(n=n, validos=int(valid.sum()))
        if kind == "num":
            d = np.array(
                [distance(a, b, k) if ok else 0.0 for ok, a, b in zip(valid, y, z)]
            )
            u = valid * np.exp2(-np.square(d / TOL[k]))
            s = (W @ u) / (W @ active.astype(float))
            info.update(
                mae=float(np.mean(d[valid])) if valid.any() else None,
                dentro=float(np.sum(valid & (d <= TOL[k] + 1e-9)) / n),
            )
        else:
            info["classes"] = {}
            vals = []
            for a in (CATS if kind == "cat" else SETS)[k]:
                if kind == "cat":
                    pos = np.array([v == a for v in y])
                    hit = np.array([v == a for v in z]) & active
                else:
                    pos = np.array([a in (v or []) for v in y])
                    hit = np.array([a in (v or []) for v in z]) & active
                ct = info["classes"][a] = {
                    "n": int(pos.sum()),
                    "vp": int((pos & hit).sum()),
                    "fp": int((~pos & hit).sum()),
                    "fn": int((pos & ~hit).sum()),
                }
                if not pos.any():
                    continue
                f = (
                    2
                    * (W @ (pos & hit).astype(float))
                    / (W @ (pos.astype(float) + hit.astype(float)))
                )
                ct["f1"] = float(f[0])
                vals.append(f)
            s = avg(vals)
            if s is None:
                continue
            if kind == "set":
                info["macro_f1"] = float(s[0])
                s = s * (W @ valid.astype(float)) / (W @ active.astype(float))
            else:
                info["acuracia"] = (
                    sum(a == b and a is not None for a, b in zip(y, z)) / n
                )
        info["pontos"] = float(s[0]) * 100
        scores.append(s)
    return avg(scores)


def blocks(rows_cor):
    q = defaultdict(dict)
    for r in rows_cor:
        i = next(k for k in COR if r["alvo"][k] == 1)
        if i in q[r["bloco"]]:
            raise ValueError("Trio com repetição")
        q[r["bloco"]][i] = r
    if any(len(t) != 3 for t in q.values()):
        raise ValueError("Trio incompleto")
    return [q[k] for k in sorted(q)]


def coronary(trios, pred, W, details):
    if not trios:
        return {}
    mask = {"A": [], "B": [], "IAMCSST": [], "IAMSSST": [], "consistentes": []}
    pairs = {"IAM": [], "OMI": []}
    for t in trios:
        z = [pred.get(t[k]["id"], {}) for k in COR]

        def vote(k, l, r):
            if not z[l] or not z[r]:
                return 0.0
            if k == "IAM":
                return win(1 - z[l]["sem_iam"], 1 - z[r]["sem_iam"])
            return win(z[l]["omi"], z[r]["omi"])

        pairs["IAM"].append(0.5 * (vote("IAM", 1, 0) + vote("IAM", 2, 0)))
        pairs["OMI"].append(vote("OMI", 2, 1))
        for tag in mask:
            ok = (
                all(r["consistente"] for r in t.values())
                if tag == "consistentes"
                else tag in (t["omi"]["janela"], t["omi"]["alta"])
            )
            mask[tag].append(ok)
    out = {}
    for name, x in pairs.items():
        out[name] = (W @ np.asarray(x)) / W.sum(axis=1)
        details[name] = dict(n=len(x), pontos=100 * float(out[name][0]), recortes={})
        for tag, ms in mask.items():
            if any(ms):
                details[name]["recortes"][tag] = dict(
                    n=sum(ms), pontos=100 * float(np.mean(np.array(x)[ms]))
                )
    return out


def fingerprint(gold):
    import hashlib

    norm = json.dumps(
        sorted(gold, key=lambda r: r["id"]), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(norm.encode()).hexdigest()


def evaluate(gold, preds, B=0, seed=1024, events=None, plugins=None, *, collect=None):
    events = EVENTS if events is None else events
    plugins = plugins or {}
    if len({e[0] for e in events}) != len(events):
        raise ValueError("Prova duplicada")
    idx = index(preds, gold)
    eg = [q for q in gold if q["tarefa"] == "ECG"]
    cg = [q for q in gold if q["tarefa"] == "COR"]
    if len(eg) + len(cg) != len(gold):
        raise ValueError("Use um adaptador de fonte")
    trios = blocks(cg)
    rng = np.random.default_rng(seed)
    W = weights(len(eg), B, rng)
    U = weights(len(trios), B, rng)
    curves = {}
    log = {}
    for v in VIEWS:
        d = log[v] = {}
        pe = [idx.get((q["id"], v), {}) for q in eg]
        pc = {q["id"]: idx.get((q["id"], v), {}) for q in cg}
        d["respostas_validas"] = {
            "ECG": sum(bool(a) for a in pe),
            "COR": sum(bool(a) for a in pc.values()),
        }
        cc = coronary(trios, pc, U, d)
        vs = curves[v] = {}
        for event, parts in events:
            a = []
            for kind, fields in parts:
                if kind == "trio":
                    s = avg([cc.get(k) for k in fields])
                elif kind in plugins:
                    s = plugins[kind](fields, eg, pe, W, d)
                elif kind in ("num", "cat", "set"):
                    s = ecgmetric(kind, fields, eg, pe, W, d)
                else:
                    raise ValueError(kind)
                a.append(s)
            vs[event] = avg(a) if all(x is not None for x in a) else None
        vs["geral"] = (
            avg(vs.values()) if all(x is not None for x in vs.values()) else None
        )
    columns = list(curves["HQ"])
    overall = {
        k: (
            sum(VIEWS[v] * curves[v][k] for v in VIEWS)
            if all(curves[v][k] is not None for v in VIEWS)
            else None
        )
        for k in columns
    }
    if collect is not None:
        collect.update(dict(curves, indice=overall))
    summary = {
        v: {k: qi(x) for k, x in a.items()}
        for v, a in dict(curves, indice=overall).items()
    }
    effects = {}
    for k in columns:
        if overall[k] is None:
            continue
        a, b, c, d = [curves[v][k] for v in VIEWS]
        effects[k] = dict(
            perda_R=qi(a - b),
            perda_N=qi(a - c),
            perda_RN=qi(a - d),
            interacao=qi(d - b - c + a),
        )
    counts = dict(
        ECG=len(eg),
        COR=len(cg),
        trios=len(trios),
        esperadas=len(gold) * 4,
        recebidas=len(idx),
    )
    return (
        dict(
            versao="1.0",
            lote=fingerprint(gold),
            B=B,
            semente=seed,
            n=counts,
            placar=summary,
            efeitos=effects,
            detalhes=log,
        ),
        overall["geral"],
    )


def oracle(gold):
    return [dict(id=r["id"], vista=v, resposta=r["alvo"]) for r in gold for v in VIEWS]
