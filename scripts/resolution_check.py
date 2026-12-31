"""Paired synthetic stimulus check for the fixed-layout pixel front end."""
import json
import cv2
import numpy as np

from ecgathlon.controls import readout
from ecgathlon.paper import make, resize
from ecgathlon.synthetic import signal


def recover(page, edge):
    small = resize(page, edge)
    restored = cv2.resize(small, page.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return readout(restored, "ECG")


def check(reader=recover):
    edges = (512, 1024, 2048, 0)
    records = {k: [] for k in edges}
    for rate in (60, 75, 90, 105):
        for width in (0.85, 1.0, 1.15):
            x = signal(rate, width)
            # Synthetic ST window in lead I, 80 to 140 ms after each R peak.
            t = (np.arange(5000) / 500) % (60 / rate)
            window = np.clip(np.minimum(t - .07, .15 - t) / .01, 0, 1)
            mask = (t[::5] >= .09) & (t[::5] <= .13)
            responses = {k: [] for k in edges}
            for dose in (-.2, -.1, 0, .1, .2):
                y = x.copy()
                y[0] += dose * window
                page = make(y, "B")
                for edge in edges:
                    z = reader(page, edge)
                    responses[edge].append(float(z[0, mask].mean()))
                    if dose == 0:
                        ref = x[:, ::5]
                        corr = np.corrcoef(ref.ravel(), z.ravel())[0, 1] if z.std() else 0
                        records[edge].append((float(corr), float(np.mean(abs(z-ref)))))
            for edge, values in responses.items():
                records[edge][-1] += (float(np.all(np.diff(values) > 0)),
                                      (values[-1]-values[0])/.4)
    return {edge: dict(n=len(v), **dict(zip(
        ("mean_waveform_r_zero_if_flat", "mean_abs_error_mV", "strict_order_fraction",
         "mean_endpoint_gain"), np.mean(v, axis=0).tolist())))
        for edge, v in records.items()}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
