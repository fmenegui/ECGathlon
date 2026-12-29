"""Comparadores de engenharia. Entrada exclusiva da imagem e metadados permitidos."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt


def peaks(x, fs):
    s = np.sqrt(np.mean(np.diff(x, axis=1, prepend=x[:, 0:1]) ** 2, axis=0))
    e = gaussian_filter1d(s, 0.016 * fs)
    m = np.median(e)
    cut = m + 0.32 * (np.quantile(e, 0.98) - m)
    p = find_peaks(
        e, height=cut, distance=round(0.3 * fs), prominence=max((cut - m) * 0.55, 1e-6)
    )[0]
    rr = np.diff(p) / fs
    if not len(rr):
        rr = np.zeros(1)
    r = np.median(rr)
    v = np.array(
        [
            len(p),
            60 / rr.mean() if rr.mean() else 0,
            rr.mean(),
            rr.std(),
            r,
            np.median(abs(rr - r)),
            np.ptp(rr),
        ]
    )
    return p, v


def ecg(y):
    x = sosfiltfilt(
        butter(2, [0.65, 36], fs=200, btype="bandpass", output="sos"), y, axis=1
    )
    p, rr = peaks(x, 200)
    p = p[(p >= 50) & (p < 1908)]
    if len(p):
        t = np.median(x[:, p[:, None] + np.arange(-50, 92)], axis=1)
        t -= np.median(t[:, 18:30], axis=1, keepdims=True)
    else:
        t = np.zeros((12, 142))
    q = t[:, 35:68]
    area = t[:, 40:62].sum(axis=1)
    return np.r_[
        rr,
        x.std(1),
        np.diff(x, axis=1).std(1),
        np.ptp(q, axis=1),
        q.max(1),
        q.min(1),
        area,
        t[:, 2:34].max(1),
        t[:, 2:34].min(1),
        t[:, 68:].max(1),
        t[:, 68:].min(1),
        t[:, ::5].ravel(),
    ]


def cor(y):
    # A folha 3 x 4 tem quatro janelas distintas e DII contínua.
    u = sosfiltfilt(
        butter(2, [0.55, 38], fs=250, btype="bandpass", output="sos"), y[3:4], axis=1
    )
    _, rr = peaks(u, 250)
    out = list(rr)
    for j in range(4):
        z = y[:3, 625 * j + 6 : 625 * (j + 1) - 6]
        x = sosfiltfilt(
            butter(2, [0.55, 38], fs=250, btype="bandpass", output="sos"), z, axis=1
        )
        p, _ = peaks(x, 250)
        p = p[(p >= 50) & (p < 493)]
        if len(p):
            t = np.median(x[:, p[:, None] + np.arange(-50, 120)], axis=1)
            t -= np.median(t[:, 7:29], axis=1, keepdims=True)
        else:
            t = np.zeros((3, 170))
        q = t[:, 28:73]
        out.extend(
            np.r_[
                x.std(1),
                np.diff(x, axis=1).std(1),
                q.max(1),
                q.min(1),
                q.mean(1),
                t[:, 70:80].mean(1),
                t[:, 80:90].mean(1),
                t[:, 90:100].mean(1),
                t[:, 99:].max(1),
                t[:, 99:].min(1),
                t[:, ::8].ravel(),
            ]
        )
    return np.asarray(out)
