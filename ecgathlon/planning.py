"""Design calculations for binary paired outcomes and bounded means."""

from functools import lru_cache
from math import ceil, log, sqrt

import numpy as np
from scipy.stats import beta, binom

TOL = 1e-11


@lru_cache(None)
def critical(N, alpha):
    # c_m = maior inteiro com CDF(nula) <= alfa/2, ou -1 para cauda vazia
    m = np.arange(N + 1)
    k = binom.ppf(alpha / 2, m, 0.5).astype(int)
    c = k - (binom.cdf(k, m, 0.5) > alpha / 2)
    assert np.all(binom.cdf(c, m, 0.5) <= alpha / 2 + 1e-14)
    assert np.all(binom.cdf(c + 1, m, 0.5) > alpha / 2 - 1e-14)
    return c


def rejection(m, c, p):
    # m discordantes. Sob a alternativa, a probabilidade de uma vitória
    # entre os discordantes é p. As duas caudas são disjuntas e simétricas sob H0.
    return binom.cdf(c, m, p) + binom.sf(m - c - 1, m, p)


def prob_at(n, d, q, alpha=0.05):
    assert 0 < d <= q <= 1
    m = np.arange(n + 1)
    return float(
        binom.pmf(m, n, q) @ rejection(m, critical(n, alpha), 0.5 * (1 + d / q))
    )


def bounds(n, d, goal, alpha=0.05):
    """Certifica uma cota para todo q em [d,1] ou mostra um q com poder insuficiente.

    Em [a,b], a probabilidade condicional de rejeição, dado m, é >= v_m
    calculada em b. A sequência h_m = min_{j>=m} v_j é não decrescente.
    A esperança de h sob Bin(n,q) é >= sua esperança sob Bin(n,a).
    Para o resto não negativo v-h, o peso de m é >= o mínimo dos pesos nas
    duas extremidades (a massa binomial é unimodal em q). A soma fornece
    um limite inferior que converge ao poder quando b-a tende a zero.
    """
    m = np.arange(n + 1)
    c = critical(n, alpha)

    def vals(q):
        v = rejection(m, c, 0.5 * (1 + d / q))
        w = binom.pmf(m, n, q)
        return w, v, float(w @ v)

    stack = [(d, 1.0, vals(d), vals(1.0))]
    cert = []
    while stack:
        a, b, left, right = stack.pop()
        wa, va, pa = left
        wb, vb, pb = right
        if min(pa, pb) < goal - TOL:
            return False, (a, pa) if pa < pb else (b, pb)
        h = np.minimum.accumulate(vb[::-1])[::-1]
        lower = float(wa @ h + np.minimum(wa, wb) @ (vb - h))
        assert lower <= min(pa, pb) + TOL
        if lower > goal + TOL:
            cert.append(
                dict(
                    n=n,
                    delta=d,
                    alpha=alpha,
                    alvo=goal,
                    qa=a,
                    qb=b,
                    poder_a=pa,
                    poder_b=pb,
                    limite_inferior=lower,
                )
            )
        else:
            if b - a < 1e-13:
                raise ArithmeticError("Não foi possível separar do limiar")
            mid = (a + b) / 2
            valmid = vals(mid)
            stack.extend([(a, mid, left, valmid), (mid, b, valmid, right)])
    cert.sort(key=lambda x: x["qa"])
    assert (
        cert[0]["qa"] == d
        and cert[-1]["qb"] == 1
        and all(x["qb"] == y["qa"] for x, y in zip(cert, cert[1:]))
    )
    return True, cert


def smallest(d, goal, alpha=0.05, limit=18000):
    # Todos os N menores precisam falhar em algum q. Elimina-se primeiro por
    # q=1. Os restantes são verificados individualmente, em ordem crescente.
    vv = rejection(np.arange(limit + 1), critical(limit, alpha), 0.5 * (1 + d))
    candidates = np.flatnonzero(vv >= goal - TOL)
    failures = []
    for value in candidates:
        n = int(value)
        # Um único q com poder < alvo é contraexemplo suficiente.
        q = 1 - 2 / n
        if q > d:
            x = prob_at(n, d, q, alpha)
            if x < goal - TOL:
                failures.append(
                    dict(delta=d, alvo=goal, alpha=alpha, n=n, q=q, poder=x)
                )
                continue
        passed, evidence = bounds(n, d, goal, alpha)
        if passed:
            assert n - 1 == np.sum(vv[1:n] < goal - TOL) + len(failures)
            return n, evidence, failures
        failures.append(
            dict(delta=d, alvo=goal, alpha=alpha, n=n, q=evidence[0], poder=evidence[1])
        )
    raise ValueError("Aumente o limite de busca")


def cp_width(n, alpha):
    # Enumera TODAS as contagens observáveis para este n.
    k = np.arange(n + 1)
    upper = np.r_[beta.isf(alpha / 2, k[:-1] + 1, n - k[:-1]), 1.0]
    widths = upper + upper[::-1] - 1
    return float(np.max(widths))


def cp_size(e, alpha):
    # Um contraexemplo central descarta N menores. Confirma o extremo enumerando k.
    n = np.arange(1, 15001)
    k = n // 2
    lower = np.zeros(len(n))
    lower[1:] = beta.ppf(alpha / 2, k[1:], n[1:] - k[1:] + 1)
    middle = beta.isf(alpha / 2, k + 1, n - k) - lower
    for size in n[middle <= 2 * e + TOL]:
        w = cp_width(int(size), alpha)
        if w <= 2 * e:
            return int(size), w
    raise ValueError("Aumente o limite de busca")


def hoeffding(e, span, alpha=0.05):
    """N suficiente para P(|erro| > e) <= alpha."""
    return ceil(span**2 * log(2 / alpha) / (2 * e**2))


def hoeff_power(d, span, alpha=0.05, power=0.8):
    """N suficiente para um teste bilateral por Hoeffding. Não é um mínimo exato."""
    return ceil(
        span**2 * (sqrt(log(2 / alpha)) + sqrt(log(1 / (1 - power)))) ** 2 / (2 * d**2)
    )
