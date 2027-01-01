import json
import unittest
from unittest.mock import patch

import numpy as np

from ecgathlon.c4.optical import measure
from ecgathlon.c4.within import adaptive_warp, anchors, stimuli
from ecgathlon.synthetic import signal
from ecgathlon.tool_controls import FIELDS, _numeric, experiment


class Adaptive(unittest.TestCase):
    def test_wide(self):
        for rate, width in [(44, 1.2), (40, 1), (50, 1.4), (65, 1)]:
            x = signal(rate, width)
            c = anchors(x)
            z = stimuli(x)
            for name in ("qrs_minus", "qrs_plus"):
                np.testing.assert_array_equal(x[:, c], z[name][:, c])
            diff = measure(z["qrs_plus"], wide=True)[1] - measure(z["qrs_minus"], wide=True)[1]
            self.assertTrue(16 <= diff <= 48)
            np.testing.assert_allclose(adaptive_warp(x, c, 0), x, atol=1e-7)

    def test_fiducials(self):
        # A known ramp exposes the actual inverse time map independently of the reader.
        x = np.tile(np.arange(5000), (12, 1))
        for delta in (16, -16):
            y = adaptive_warp(x, [500, 1000, 1500], delta)
            self.assertTrue((np.diff(y) > 0).all())
            for side in (-1, 1):
                for edge in (23, 38, 42, 50):
                    self.assertEqual(y[0, 1000 + side*(edge + delta//4)], 1000 + side*edge)


class Control(unittest.TestCase):
    def test_nonnumeric(self):
        for v in (None, True, float("inf"), "nan", 0):
            with self.assertRaises(ValueError):
                _numeric(json.dumps(dict.fromkeys(FIELDS, v)))

    @patch("ecgathlon.tool_controls.sheet", side_effect=lambda p: p)
    def test_retry_and_swap(self, _):
        def generate(p, history, budget):
            self.assertEqual(budget, 4096)
            if history:
                self.assertIn("SyntaxError", history[0][1])
                return "ok"
            return "fail"

        def execute(p, code):
            if code == "fail":
                raise ValueError("SyntaxError: missing bracket")
            if p == 5:
                return ""
            return json.dumps(dict.fromkeys(FIELDS, p))

        out = experiment(range(1, 6), generate, lambda p,d,m: m or d or "single",
                         lambda p: "draft", seed=0, execute=execute)
        self.assertEqual((out["valid"], out["paired"]), (4, 3))
        self.assertTrue(out["coding_evaluable"])
        self.assertFalse(out["contrast_evaluable"])
        for i, row in enumerate(out["rows"], 1):
            self.assertEqual(row["neutral"], "draft")
            self.assertEqual(row["direct"], "single")
            self.assertEqual(row["attempts"], 4 if i == 5 else 2)
            if row["swapped"]:
                self.assertNotEqual(row["swapped"], row["real"])
