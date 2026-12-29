"""Development analysis with patient weighting, stratified resampling and matched permutations."""

import itertools

import numpy as np

from .metrics import MEAS, SCALE, groups

SEED = 20261229
NBOOT = 10000
NPERM = 19999


def delta(z, y):
    e = np.abs(z - y)
    e[..., 3] = np.abs((z[..., 3] - y[..., 3] + 180.0) % 360.0 - 180.0)
    return e


def win(a):
    return np.where(a > 1e-10, 1.0, np.where(a < -1e-10, 0.0, 0.5))


def ci(v):
    return np.quantile(v, [0.025, 0.975])


class Design:
    def __init__(self, codes, y, rep=NBOOT, per=NPERM, seed=SEED):
        self.y = np.array(y, float)
        self.n = len(y)
        self.codes = codes
        self.g = [np.array(g) for g in groups(codes)]
        if not self.g or min(map(len, self.g)) < 2:
            raise ValueError("Design requires groups of at least two")
        rng = np.random.default_rng(seed)
        self.perm = np.zeros((per, self.n), np.int32)
        self.boot = np.zeros((rep, self.n), float)
        for I in self.g:
            m = len(I)
            self.perm[:, I] = I[rng.random((per, m)).argsort(axis=1)]
            self.boot[:, I] = rng.multinomial(m, np.ones(m) / m, size=rep)
        self.i, self.j, self.w = map(
            np.asarray,
            zip(
                *[
                    (i, j, 2.0 / (len(g) - 1) / self.n)
                    for g in self.g
                    for i, j in itertools.combinations(g, 2)
                ]
            ),
        )
        assert np.isclose(self.w.sum(), 1.0)
        self.sep = delta(self.y[self.i], self.y[self.j])

    def score(self, z, y=None, width=0.0):
        if y is None:
            y = self.y
        n = self.n
        distances = np.maximum(0, delta(z[:, None, :], y[None, :, :]) - width) / SCALE
        margin = distances - distances[np.arange(n), np.arange(n)][:, None, :]
        votes = win(margin)
        h = (votes + votes.swapaxes(0, 1)) / 2
        scores = h[self.i, self.j]
        estimate = self.w @ scores
        directed = np.zeros_like(z)
        pseudo = np.zeros_like(z)
        rank = np.zeros((n, n))
        for I in self.g:
            m = len(I)
            idx = np.ix_(I, I)
            directed[I] = (votes[idx].sum(1) - 0.5) / (m - 1)
            avg = directed[I].mean(0)
            row = (h[idx].sum(1) - 0.5) / (m - 1)
            if m > 2:
                leave = (m * avg - 2 * row) / (m - 2)
                pseudo[I] = m * avg - (m - 1) * leave
            else:
                pseudo[I] = avg
            e = distances[idx]
            # Rank each possible truth for this prediction against all other truths in the same group.
            # Iterate over predictions to avoid a cubic temporary array.
            for row, patient in enumerate(I):
                rank[patient, I] = (
                    (win(e[row, None, :, :] - e[row, :, None, :]).sum(1) - 0.5)
                    / (m - 1)
                ).mean(-1)
        assert np.allclose(estimate, directed.mean(0)) and np.allclose(
            estimate, pseudo.mean(0)
        )
        assert np.isclose(np.trace(rank) / n, estimate.mean())
        return dict(by=estimate, rows=directed, ps=pseudo, rank=rank, pairs=scores)

    def uncertainty(self, res):
        pseudoval = res["ps"].mean(1)
        boot = self.boot @ pseudoval / self.n
        null = res["rank"][np.arange(self.n)[None, :], self.perm].mean(1)
        obs = res["by"].mean()
        pv = (1 + int((null >= obs - 1e-12).sum())) / (1 + len(null))
        return boot, null, pv


def distance_curve(d, sc, tag, allowed=(0, 1, 2, 3)):
    """Weighted isotonic trend on unique positive separations. Auxiliary binned values."""
    summary = []
    points = []
    bins = []
    for j in allowed:
        sep = d.sep[:, j]
        a = sc["pairs"][:, j]
        m = sep > 0
        x, gid = np.unique(sep[m], return_inverse=True)
        weights = np.bincount(gid, d.w[m])
        sums = np.bincount(gid, d.w[m] * a[m])
        blocks = []
        for k in range(len(x)):
            blocks.append((k, k, weights[k], sums[k]))
            while (
                len(blocks) > 1
                and blocks[-2][3] / blocks[-2][2]
                > blocks[-1][3] / blocks[-1][2] + 1.0e-12
            ):
                b = blocks.pop()
                prev = blocks.pop()
                blocks.append((prev[0], b[1], prev[2] + b[2], prev[3] + b[3]))
        fit = np.zeros_like(x)
        for left, right, w, s in blocks:
            fit[left : right + 1] = s / w
        assert (np.diff(fit) >= -1e-10).all()
        hit = np.flatnonzero(fit >= 0.75 - 1e-10)
        thresh = x[hit[0]] if len(hit) > 0 else None
        tail = sep >= thresh if thresh is not None else np.zeros_like(sep, bool)
        npat = len(np.unique(np.r_[d.i[tail], d.j[tail]]))
        supported = bool(npat >= 20 and tail.sum() >= 15)
        summary.append(
            dict(
                model=tag,
                field=MEAS[j],
                threshold75=thresh,
                patients_tail=npat,
                pairs_tail=int(tail.sum()),
                supported75=thresh if supported else None,
                max_sep=float(x[-1]) if len(x) else None,
                pct_identical=d.w[~m].sum(),
                note="supported"
                if supported
                else "tail_only"
                if thresh is not None
                else "not_reached",
            )
        )
        for i, t in enumerate(x):
            points.append(
                dict(
                    model=tag,
                    field=MEAS[j],
                    difference=t,
                    isotonic=fit[i],
                    empirical=sums[i] / weights[i],
                    mass=weights[i],
                    n=int((sep == t).sum()),
                )
            )
        cuts = (
            [0, 2, 5, 10, 15, 20, 30, 50, 90],
            [0, 4, 8, 12, 16, 24, 32, 48, 96],
            [0, 8, 16, 24, 32, 48, 64, 96, 192],
            [0, 5, 10, 15, 25, 40, 60, 90, 180],
        )[j]
        for f, t in zip(cuts, cuts[1:]):
            mask = (sep > f) & (sep <= t)
            if not mask.any():
                continue
            bins.append(
                dict(
                    model=tag,
                    field=MEAS[j],
                    lower_open=f,
                    upper=t,
                    pairs=int(mask.sum()),
                    patients=len(np.unique(np.r_[d.i[mask], d.j[mask]])),
                    average_difference=np.average(sep[mask], weights=d.w[mask]),
                    preference=np.average(a[mask], weights=d.w[mask]),
                )
            )
    return summary, points, bins
