"""Paired stimuli for development only. These are engineering perturbations."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt


def _strip(signal):
    x = np.asarray(signal, dtype=float)
    if x.shape != (12, 5000) or not np.isfinite(x).all():
        raise ValueError("Expected a finite 12-lead 500 Hz strip of ten seconds")
    return x


def rotate(signal, degrees):
    """Rotate the frontal plane. Project both arms identically, including zero."""
    x = _strip(signal)
    if not np.isfinite(degrees) or abs(degrees) > 90:
        raise ValueError("Invalid rotation")
    h = np.sqrt(3) / 2
    basis = np.array([[1, 0], [.5, h], [-.5, h], [-.75, -h/2],
                      [.75, -h/2], [0, h]])
    theta = np.deg2rad(degrees)
    s, c = np.sin(theta), np.cos(theta)
    output = x.copy()
    output[:6] = basis @ np.array([[c, -s], [s, c]]) @ np.linalg.pinv(basis) @ x[:6]
    return output


def anchors(signal):
    """Detect common beat centers. Use the same centers in both arms."""
    x = _strip(signal)
    sos = butter(2, [6, 30], fs=500, btype="bandpass", output="sos")
    energy = gaussian_filter1d(np.sum(sosfiltfilt(sos, x)**2, axis=0), 8)
    peaks, _ = find_peaks(energy, distance=130,
                          prominence=.15*np.quantile(energy, .985))
    return peaks


def warp(signal, centers, delta_ms, half_ms=32., support_ms=120.):
    """Move window boundaries by +/- delta_ms/2 with fixed center and outer anchors.

    This specifies window displacement, not a new clinical QRS annotation.
    """
    x = _strip(signal)
    peaks = np.asarray(centers, float)
    inner, outer = half_ms/2, support_ms/2
    shoulder = 30.0
    shift = delta_ms / 4
    dest = inner + shift
    if (peaks.ndim != 1 or len(peaks) < 3 or not np.isfinite(peaks).all()
            or not np.isfinite(outer) or not 0 < inner < shoulder < outer
            or not 0 < dest < shoulder + shift < outer or np.any(np.diff(peaks) <= 2*outer)
            or peaks[0] < 0 or peaks[-1] >= x.shape[1]):
        raise ValueError("Invalid anchors or non-monotone time map")
    grid = np.arange(x.shape[1], dtype=float)
    source = grid.copy()
    for peak in peaks:
        region = abs(grid-peak) < outer
        source[region] = peak + np.interp(
            grid[region]-peak, [-outer, -shoulder-shift, -dest, 0, dest, shoulder+shift, outer],
            [-outer, -shoulder, -inner, 0, inner, shoulder, outer])
    # Endpoints may have incomplete beats. Keep the map local.
    return np.stack([np.interp(source, grid, row) for row in x])


def stimuli(signal, angle=30., shift=16.):
    if angle <= 0 or shift <= 0:
        raise ValueError("Expected positive doses")
    peaks = anchors(signal)
    return dict(axis_minus=rotate(signal, -angle), axis_plus=rotate(signal, angle),
                qrs_minus=warp(signal, peaks, -shift),
                qrs_plus=warp(signal, peaks, shift))


def responses(pred, *, angle=30., shift=16.):
    """One paired stimulus success per person per domain. No credit for missing data."""
    pred = {k: np.asarray(v, float) for k,v in pred.items()}
    axis = (pred['axis_plus'][3] - pred['axis_minus'][3] + 180) % 360 - 180
    qrs = pred['qrs_plus'][1] - pred['qrs_minus'][1]
    return bool(abs(axis-2*angle) <= angle), bool(abs(qrs-2*shift) <= shift)
