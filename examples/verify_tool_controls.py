"""Run python -m examples.verify_tool_controls [path to rendered Dev100 directory]."""
import hashlib
import json
import sys
from pathlib import Path

from ecgathlon.c4.optical import measure
from ecgathlon.c4.within import adaptive_warp, anchors, warp
from ecgathlon.synthetic import signal
from ecgathlon.tool_controls import positive_control


def factorial():
    counts = {}
    for rate in [40, 44, 48, 50, 55, 60, 65, 70]:
        for width in [.85, 1, 1.2, 1.4]:
            x = signal(rate, width)
            c = anchors(x)
            group = "wide" if measure(x)[1] >= 150 else "other"
            for wide in [False, True]:
                for fn in (warp, adaptive_warp):
                    a, b = [measure(fn(x, c, d), wide=wide)[1] for d in [16, -16]]
                    key = (group, wide, fn.__name__)
                    counts.setdefault(key, []).append(16 <= a-b <= 48)
    for key, values in counts.items():
        print(*key, int(sum(values)), "/", len(values))


def check(root):
    entries = json.loads((root / "manifest.json").read_text())[:20]
    if len(entries) != 20:
        raise ValueError("Expected twenty development pages")
    complete = 0
    for row in entries:
        name = row["case"]
        if not name.isalnum():
            raise ValueError("Invalid fixture name")
        panels = [(root / f"{name}_{i}.png").read_bytes() for i in range(4)]
        if [hashlib.sha256(p).hexdigest() for p in panels] != row["png_sha256"]:
            raise ValueError("Panel mismatch")
        complete += int(all(x is not None for x in positive_control(panels)))
    print("Complete optical outputs", complete, "/", len(entries))


if __name__ == "__main__":
    factorial()
    if len(sys.argv) == 2:
        check(Path(sys.argv[1]))
