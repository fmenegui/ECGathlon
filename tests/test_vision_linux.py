"""Explicit integration profile for a Linux worker with user namespaces."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ecgathlon.sandbox import sandbox
from ecgathlon.vision_smoke import page, validate


class InputTests(unittest.TestCase):
    def test_input_limits(self):
        for png, code in [(b"bad", "pass"), (page(60), "a"*65537)]:
            with self.assertRaises(ValueError):
                sandbox(png, code)


@unittest.skipUnless(os.getenv("ECGATHLON_LINUX_TESTS") == "1", "Linux integration profile")
class LinuxTests(unittest.TestCase):
    def test_isolation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, ECG_TEST_MARKER="marker"):
            marker = Path(tmp, "marker")
            marker.write_text("synthetic")
            code = f"""
import os, socket, resource
assert not os.path.exists({str(marker)!r})
assert not os.path.exists('/proc')
assert os.getenv('ECG_TEST_MARKER') is None
assert sorted(os.listdir('/input')) == ['ecg.png', 'program.py']
assert resource.getrlimit(resource.RLIMIT_CPU) == (5, 5)
assert resource.getrlimit(resource.RLIMIT_AS)[1] == 1610612736
for call in (socket.socket, lambda: socket.socket(socket.AF_UNIX), os.fork,
             lambda: open('/input/ecg.png', 'wb'), lambda: open('/output', 'w')):
    try:
        call()
    except OSError:
        continue
    raise AssertionError('operation unexpectedly allowed')
print('ok')
"""
            self.assertEqual(sandbox(page(60), code), "ok")

    def test_resource_limits(self):
        for code in ("print('x'*100000)", "bytearray(2**31)", "while True: pass"):
            with self.subTest(code=code), self.assertRaises((ValueError, TimeoutError)):
                sandbox(page(60), code)

    def test_paired_rate(self):
        self.assertEqual(len(validate()), 5)

    def test_runner(self):
        from ecgathlon.datasets import Dataset
        from ecgathlon.runner import run, score

        from ecgathlon.vision_tracks import reader

        def step(q, history, track):
            if not history and track == "coding":
                return "python", "print(len(open('ecg.png','rb').read()))"
            if not history and track == "calculator":
                return "calculate", ["add", 1, 1]
            if track == "coding":
                self.assertEqual(int(history[0][2]), len(q.png))
            if track == "calculator":
                self.assertEqual(history[0][2], 2)
            return "answer", {}

        data = Dataset("smoke")
        with tempfile.TemporaryDirectory() as root:
            for name in ("direct", "calculator", "coding"):
                out = Path(root, name)
                pred = run(data, out, model="synthetic", revision="test", track=name,
                           predict=reader(name, step, budget=1, sandbox=sandbox))
                self.assertEqual(len(pred), 16)
                self.assertEqual(json.loads((out/"run.json").read_text())["track"], name)
                score(data, pred, out, bootstrap=0)

    def test_error_message(self):
        with self.assertRaisesRegex(ValueError, "Line 1: ZeroDivisionError"):
            sandbox(page(60), "print(1/0)")
