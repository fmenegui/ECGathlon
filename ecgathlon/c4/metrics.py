"""ECGathlon. C4 field concordance and independent-pair inference."""

import math
from collections import Counter, defaultdict
from decimal import Decimal
from statistics import NormalDist

import numpy as np

MEAS = ("hr_bpm", "qrs_ms", "qt_ms", "axis_deg")
FIELDS = ("fc_bpm", "qrs_ms", "qt_ms", "eixo_qrs")
SCALE = np.array([5.0, 16.0, 24.0, 15.0])
EPS = 1.0e-10


def vector(data):
    values = []
    for i, k in enumerate(FIELDS):
        v = data.get(k)
        if (
            type(v) not in (float, int)
            or not math.isfinite(v)
            or (i == 3 and abs(v) > 180)
            or (i < 3 and v <= 0)
        ):
            v = np.nan
        values.append(v)
    return values


def errors(z, y):
    d = np.abs(z - y)
    d[..., 3] = np.abs((z[..., 3] - y[..., 3] + 180.0) % 360.0 - 180.0)
    return d / SCALE


def groups(codes):
    g = defaultdict(list)
    for i, c in enumerate(codes):
        if not c:
            raise ValueError("Falta o conjunto de referência")
        g[tuple(sorted(c))].append(i)
    return list(g.values())


def concordance(z, y, g, fields=(0, 1, 2, 3)):
    """Um valor por pessoa com par. Nan se grupo unitário, 0,5 se predição incompleta."""
    if y.shape != z.shape or y.shape != (len(y), 4) or not np.isfinite(y).all():
        raise ValueError("Referências ou matrizes incompatíveis")
    if sorted(i for block in g for i in block) != list(range(len(y))):
        raise ValueError("Grupos devem particionar as pessoas")
    r = np.full(len(y), np.nan)
    for I in g:
        m = len(I)
        if m < 2:
            continue
        i = np.array(I)
        e = errors(z[i, None, :], y[None, i, :])[..., list(fields)].mean(-1)
        margin = e - e.diagonal()[:, None]
        valid = np.isfinite(e.diagonal())
        vote = np.where(margin > EPS, 1.0, np.where(margin < -EPS, 0.0, 0.5))
        np.fill_diagonal(vote, 0.0)
        r[i] = np.where(valid, vote.sum(1) / (m - 1), 0.5)
    return r


def sample_size(alpha=0.05, power=0.8, gain=0.05):
    """Cota suficiente para teste de Hoeffding unilateral e aproximação normal conservadora."""
    if not (0 < alpha < 0.5 and 0.5 < power < 1 and 0 < gain < 0.5):
        raise ValueError()
    z = NormalDist().inv_cdf
    lower = math.ceil(
        (math.sqrt(math.log(1 / alpha)) + math.sqrt(math.log(1 / (1 - power)))) ** 2
        / (2 * gain**2)
    )
    approx = math.ceil((z(1 - alpha) + z(power)) ** 2 / (4 * gain**2))
    return dict(
        delta=gain, alpha=alpha, power=power, normal_pairs=approx, hoeffding_pairs=lower
    )


def balanced(z, y, g):
    """Chance de preferência média nos quatro campos com igual peso."""
    return np.mean([concordance(z, y, g, (j,)) for j in range(4)], axis=0)


def exact_test(k, units):
    """Cauda unilateral exata por troca dentro de pares independentes.
    k são os créditos inteiros por par, contando 2 por vitória e 1 por empate.
    units é o total possível por par, 16 vezes o número de repetições.
    """
    counts = Counter(abs(2 * int(t) - units) for t in k)
    n = 0
    poly = [1]
    for w, freq in sorted(counts.items()):
        if w == 0:
            continue
        n += freq
        part = [math.comb(freq, i) for i in range(freq + 1)]
        new = [0] * (len(poly) + w * freq)
        for j, a in enumerate(poly):
            if a:
                for i, c in enumerate(part):
                    new[j + w * i] += a * c
        poly = new
    base = sum(min(int(t), units - int(t)) for t in k)
    tail = sum(poly[max(0, int(sum(k)) - base) :])
    p = tail / (1 << n)
    return p if p > 0 else format(Decimal(tail) / Decimal(1 << n), ".14E")


def paired_balanced(pred, truth, pair_index):
    """Amostra de pares disjuntos com peso igual. Identidade dos pares validada pelo organizador.
    Entrada pred[n,R,4] ou [n,4]. Referência finita [n,4]. Ausências com NaN.
    """
    a = np.asarray(pred, dtype=float)
    y = np.asarray(truth, dtype=float)
    if a.ndim == 2:
        a = a[:, None, :]
    pairs = list(pair_index)
    if (
        not pairs
        or any(
            len(I) != 2
            or any(
                isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                for i in I
            )
            for I in pairs
        )
        or sorted(i for I in pairs for i in I) != list(range(len(y)))
    ):
        raise ValueError("Pares inválidos")
    if (
        a.ndim != 3
        or a.shape[1] < 1
        or y.shape != (len(a), 4)
        or a.shape[2] != 4
        or not np.isfinite(y).all()
    ):
        raise ValueError("Entrada inválida")
    if (y[:, :3] <= 0).any() or (np.abs(y[:, 3]) > 180).any():
        raise ValueError("Referência inválida")
    a = a.copy()
    a[~np.isfinite(a)] = np.nan
    a[:, :, :3] = np.where(a[:, :, :3] > 0, a[:, :, :3], np.nan)
    a[:, :, 3] = np.where(np.abs(a[:, :, 3]) <= 180, a[:, :, 3], np.nan)
    ii = np.asarray(pairs)
    delta = errors(a[ii], y[ii[:, ::-1], None, :]) - errors(a[ii], y[ii][:, :, None, :])
    pts = np.where(delta > EPS, 2, np.where(delta < -EPS, 0, 1))
    k = pts.sum(axis=(1, 2, 3))
    units = 16 * a.shape[1]
    n = len(k)
    m = float(k.sum() / (units * n))
    rad = math.sqrt(math.log(40) / (2 * n))
    v = np.isfinite(delta)
    return dict(
        pairs=n,
        estimate=m,
        by_field=(pts.mean(axis=(0, 1, 2)) / 2).tolist(),
        coverage=float(v.mean()),
        complete_four=float(v.all(-1).mean()),
        operational=float(np.where(v, pts, 0).mean() / 2),
        p_one_sided=exact_test(k, units),
        ci95_hoeffding=[max(0.0, m - rad), min(1.0, m + rad)],
    )
