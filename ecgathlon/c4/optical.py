"""Fixed-geometry pixel control for synthetic paper. Exploratory research only."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt


def recover(sheet):
    # Geometria e ponto zero conhecidos no simulador, grade cinza clara.
    a = cv2.resize(sheet, (2240, 3264), interpolation=cv2.INTER_LINEAR)
    out = []
    for i in range(12):
        x0 = 96 + 1120 * (i // 6)
        y0 = 312 + 528 * (i % 6)
        region = a[y0 - 245 : y0 + 246, x0 : x0 + 1001].astype(float)
        ink = np.maximum(0, 201 - region)
        den = ink.sum(0)
        keep = np.where(den > 0)[0]
        if len(keep) < 10:
            return None
        val = (np.arange(245, -246, -1) @ ink[:, keep]) / (40 * den[keep])
        out.append(np.interp(np.arange(5000) / 5, keep, val))
    return np.stack(out)


def measure(x, *, wide=False, short=False):
    """Estimativa por energia do QRS e batimento mediano multiderivação, a 500 Hz."""
    out = np.full(4, np.nan)
    if x is None:
        return out
    bp = sosfiltfilt(butter(2, [6, 30], fs=500, btype="bandpass", output="sos"), x)
    energy = gaussian_filter1d((bp**2).sum(axis=0), 8)
    peaks, _ = find_peaks(
        energy, prominence=0.15 * np.quantile(energy, 0.985), distance=130
    )
    if short:
        # Only QRS and axis. Avoid inventing beats, rate or QT from a short crop.
        beats = [x[:, p-100:p+100] for p in peaks if 100 <= p <= x.shape[1]-100]
        if not beats:
            return out
        beat = gaussian_filter1d(np.median(beats, axis=0), 2, axis=1)
        return _boundaries(beat, out, True, None)
    if len(peaks) < 3:
        return out
    cycle = float(np.median(np.diff(peaks)))
    out[0] = 30000 / cycle
    t = [x[:, p - 100 : p + 320] for p in peaks if p >= 100 and p + 320 <= 5000]
    if len(t) < 2:
        return out
    beat = gaussian_filter1d(np.median(t, axis=0), 2, axis=1)
    return _boundaries(beat, out, wide, cycle)


def _boundaries(beat, out, wide, cycle):
    grad = gaussian_filter1d(np.linalg.norm(np.gradient(beat, axis=1), axis=0), 2)
    noise = grad[22:36] if wide else grad[40:60]
    h = max(0.085 * grad[75:125].max(), 2 * np.median(noise))
    lo, hi = (40, 161) if wide else (65, 155)
    active = np.flatnonzero(grad[lo:hi] > h) + lo
    if len(active) < 3:
        return out
    # Região de atividade dominante do QRS, com lacunas de até 24 ms
    peak = 75 + np.argmax(grad[75:125])
    active = min(
        np.split(active, np.flatnonzero(np.diff(active) > 12) + 1),
        key=lambda a: np.min(abs(a - peak)),
    )
    onset, end = int(active.min()), int(active.max())
    if end - onset < 10:
        return out
    out[1] = (end - onset) * 2
    base = np.median(beat[:, onset - 18 : onset - 3], axis=1)
    v = beat - base[:, None]
    area = v[:, onset : end + 1].sum(1)
    if np.hypot(area[0], area[5]) > 1e-6:
        out[3] = np.degrees(np.arctan2(2 * area[5] / np.sqrt(3), area[0]))
    if cycle is None:
        return out
    # QT aproximado por tangente na descida da norma multiderivação
    mag = gaussian_filter1d(np.linalg.norm(v, axis=0), 5)
    left = max(160, end + 30)
    right = min(390, 100 + int(0.83 * cycle))
    if right <= left + 28:
        return out
    p = left + np.argmax(mag[left : right - 12])
    m = np.gradient(mag)
    turn = p + np.argmin(m[p:right])
    if m[turn] >= -1.0e-6:
        return out
    intercept = turn - mag[turn] / m[turn]
    if intercept < right + 10 and intercept > turn:
        out[2] = (intercept - onset) * 2
    return out
