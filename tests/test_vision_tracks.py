import unittest
from types import SimpleNamespace

from ecgathlon.vision_tracks import calculate, reader


class TestVisionTracks(unittest.TestCase):
    def test_math(self):
        self.assertEqual(calculate("div", 60000, 800), 75)
        for args in [("eval", "1"), ("sqrt", True), ("sqrt", float("nan")), ("add", [1], 2)]:
            with self.assertRaises(ValueError):
                calculate(*args)

    def test_boundaries(self):
        def step(q, history, track):
            if history:
                return "answer", {"fc_bpm": history[-1][2]}
            return "calculate", ["div", 60000, 800]

        self.assertEqual(reader("direct", step, budget=1)(None), {})
        self.assertEqual(reader("calculator", step, budget=0)(None), {})
        self.assertEqual(reader("calculator", step, budget=1)(None), {"fc_bpm": 75})
        with self.assertRaises(ValueError):
            reader("coding", step, budget=1)

    def test_backend_and_reset(self):
        calls = []

        def backend(png, code):
            calls.append((png, code))
            return "ok"

        def step(q, history, track):
            return ("answer", history[0][2]) if history else ("python", "example")

        predict = reader("coding", step, budget=1, sandbox=backend)
        for png in (b"a", b"b"):
            self.assertEqual(predict(SimpleNamespace(png=png)), "ok")
        self.assertEqual(calls, [(b"a", "example"), (b"b", "example")])
        self.assertEqual(reader("calculator", step, budget=1)(None), {})
