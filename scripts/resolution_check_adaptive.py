"""Template-assisted diagnostic. Only applicable to known, aligned synthetic paper."""
import json
from functools import lru_cache

import numpy as np

from ecgathlon.paper import XS, make, resize
if __package__:
    from .resolution_check import check
else:
    from resolution_check import check


@lru_cache(maxsize=4)
def background(edge):
    return resize(make(np.zeros((12, 5000)), "D"), edge).astype(float)


def centroid(page, edge):
    ink = np.maximum(background(edge) - resize(page, edge), 0)
    sy, sx = np.array(ink.shape) / page.shape
    time = np.arange(1000) + .5
    traces = []
    for x in XS:
        left, right = round(x*sx), round((x+1000)*sx)
        columns = (np.arange(left, right)+.5)/sx - x
        for i in range(6):
            center = 312 + 528*i
            top, bottom = round((center-264)*sy), round((center+264)*sy)
            y = (center - (np.arange(top, bottom)+.5)/sy)/40
            a = ink[top:bottom, left:right]
            w = a.sum(axis=0)
            ok = w > 0
            if not ok.any():
                traces.append(np.zeros(1000))
                continue
            levels = (y[:, None]*a).sum(axis=0)[ok]/w[ok]
            traces.append(np.interp(time, columns[ok], levels))
    return np.array(traces)


if __name__ == "__main__":
    print(json.dumps(check(centroid), indent=2))
