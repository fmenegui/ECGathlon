"""Regression and finite-grid checks. Proofs are in docs/paired-accuracy.md."""

import itertools
import math
import unittest
from copy import deepcopy

from ecgathlon.paired_accuracy import _observations, component, evaluate, loss, sign_bound
from ecgathlon.placar import oracle
from examples.compare_accuracy import compare, inflation
from examples.skill_readers import fixture, submission


def one(field, a, b, x, y):
    return component(_observations(field, a, b, x, y), min_gap=.001)


class TestPairedAccuracy(unittest.TestCase):
    def test_original_failure_and_monotone_exaggeration(self):
        old, new, contrast = compare(*inflation())
        self.assertAlmostEqual(old, 258.89325446)
        self.assertAlmostEqual(new, -114.28571429)
        self.assertAlmostEqual(contrast, 67.85714286)
        vals = [compare(*inflation(i))[1] for i in (0, .1, .25, .5, .75, 1)]
        self.assertEqual(vals[0], 100)
        self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])))

    def test_anchors_and_gate(self):
        g = fixture()
        perfect = evaluate(g, oracle(g), min_gap=.01)
        self.assertEqual(100, perfect["accuracy"])
        self.assertAlmostEqual(perfect["nonrate_screen"]["p_bound"], math.exp(-10))
        for mode in ("constant", "rate", "blank"):
            out = evaluate(g, submission(g, mode), min_gap=.01)
            self.assertEqual(out["nonrate_screen"]["p_bound"], 1)
        self.assertAlmostEqual(compare(g, submission(g, "constant"))[1], 0)

    def test_bounds_exchangeability_and_omissions(self):
        for k, values in [
            ("qrs_ms", [10, 30, 31, 40, 100]),
            ("eixo_qrs", [-179, -90, 0, 90, 179]),
            ("ritmo", ["FA", "SINUSAL", "OUTRO"]),
            ("cinc", [[], ["NORM"], ["AFIB/AFL"], ["NORM", "AFIB/AFL"]]),
            ("OMI", [0, .1, .5, 1]),
        ]:
            for a, b in itertools.combinations(values, 2):
                for x, y in itertools.product(values + [None], repeat=2):
                    v = one(k, a, b, x, y)
                    w = one(k, a, b, y, x)
                    self.assertAlmostEqual(v["contrast"] + w["contrast"], 0)
                    self.assertLessEqual(v["accuracy"] + w["accuracy"], 1e-9)
                    self.assertLessEqual(v["accuracy"], v["contrast"] + 1e-9)
                    self.assertLessEqual(abs(v["contrast"]), 100.000000001)
                    omitted = one(k, a, b, None, y)
                    self.assertLessEqual(omitted["accuracy"], v["accuracy"] + 1e-9)

    def test_constant_impossibility(self):
        near = one("qrs_ms", 100, 120, 100, 100)
        far = one("qrs_ms", 100, 120, 180, 180)
        self.assertEqual(near["contrast"], far["contrast"])
        self.assertGreater(near["accuracy"], far["accuracy"])

    def test_angle_wrap_and_set_permutations(self):
        self.assertAlmostEqual(loss("eixo_qrs", 179, -179), 2/17)
        self.assertEqual(loss("cinc", ["A", "B"], ["B", "A"]), 0)
        self.assertEqual(loss("cinc", [], []), 0)
        self.assertEqual(loss("cinc", None, []), 1)

    def test_reject_low_gap_and_partial_roster(self):
        g, p = inflation()
        with self.assertRaises(ValueError):
            evaluate(g, p, min_gap=.3)
        with self.assertRaises(ValueError):
            evaluate(g, p[:-1], min_gap=.01)
        for floor in (0, -1, float("nan"), 2):
            with self.assertRaises(ValueError):
                evaluate(g, p, min_gap=floor)

    def test_invalid_prediction_counts_as_missing(self):
        g = fixture(1)
        p = deepcopy(oracle(g))
        p[0]["resposta"] = {"qrs_ms": float("nan")}
        invalid = evaluate(g, p, min_gap=.01)
        p[0]["resposta"] = {}
        self.assertEqual(invalid, evaluate(g, p, min_gap=.01))
        self.assertLess(invalid["coverage"], 1)

    def test_sign_bound_under_exact_null(self):
        self.assertEqual(sign_bound([]), 1)
        p = [sign_bound([i * sign for i, sign in enumerate(signs, 1)])
             for signs in itertools.product((-1, 1), repeat=10)]
        for a in (.01, .025, .05, .1, .5):
            self.assertLessEqual(sum(v <= a for v in p) / len(p), a)

    def test_crossed_contrast_can_reward_abstention(self):
        wrong = one("qrs_ms", 100, 120, 120, 100)
        blank = one("qrs_ms", 100, 120, None, None)
        self.assertLess(wrong["contrast"], blank["contrast"])
        self.assertGreater(wrong["accuracy"], blank["accuracy"])
