from .protocolo import DELTAS, V


def axis(x):
    x = (x + 180) % 360 - 180
    if -30 <= x <= 90:
        return "USUAL"
    if -90 <= x < -30:
        return "ESQUERDA"
    return "DIREITA" if x > 90 or x == -180 else "EXTREMO"


def pol(x):
    return "POSITIVA" if x >= 0.05 else "NEGATIVA" if x <= -0.05 else "BAIXA"


def trend(diff):
    return "SOBE" if diff > 0.10 else "DESCE" if diff < -0.10 else "ESTAVEL"


def cross(d):
    for l in V:
        r, s = d.get("R_" + l), d.get("S_" + l)
        if r is None or s is None or (r == s == 0):
            return None
        if r >= abs(s):
            return l
    return "SEM"


def categories(m, sex):
    out = {}
    for k, name, f in [
        ("eixo_qrs", "eixo", axis),
        ("p_ms", "p", lambda a: "PROLONGADA" if a >= 120 else "NAO_PROLONGADA"),
        (
            "pr_ms",
            "pr",
            lambda a: "CURTO" if a < 120 else "LONGO" if a > 200 else "USUAL",
        ),
        ("qrs_ms", "qrs", lambda a: "LARGO" if a >= 120 else "ESTREITO"),
        (
            "qtcf_ms",
            "qtcf",
            lambda a: "LONGO" if a > (470 if sex == "F" else 450) else "NAO_LONGO",
        ),
        ("P_II", "p_II", pol),
        ("T_V5", "t_V5", pol),
    ]:
        if k in m:
            out[name] = f(m[k])
    for k, a, b in zip(DELTAS, V, V[1:]):
        if "R_" + a in m and "R_" + b in m:
            out[k] = trend(round(m["R_" + b] - m["R_" + a], 6))
    t = cross(m)
    if t:
        out["transicao"] = t
    return out
