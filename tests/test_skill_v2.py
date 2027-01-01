"""Synthetic stress tests only. No identifiers, images or model calls."""

import math
import unittest
from copy import deepcopy

from ecgathlon.placar import oracle
from ecgathlon.protocolo import COR, SETS, TOL
from examples.skill_readers import fixture, score, submission
from ecgathlon.skill_v2 import (
    GATES, INTERPRETATION, MEASUREMENT, evaluate, holm_gates, normalized, profile,
)


class SkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gold = fixture()
        cls.scores = {name: score(cls.gold, name) for name in (
            "perfect", "constant", "random", "five_percent", "rate", "two_sigma", "blank"
        )}

    def test_anchors_and_negative_scores(self):
        self.assertEqual(self.scores["perfect"]["skill"], 100)
        self.assertEqual(self.scores["constant"]["skill"], 0)
        self.assertLess(self.scores["blank"]["skill"], 0)
        self.assertEqual(self.scores["perfect"]["eligibility"], "not_assessed")
        self.assertEqual(self.scores["blank"]["views"]["HQ"]["coronary"]["IAM"], -100)

    def test_sparse_rate_and_noisy_readers(self):
        r = self.scores
        self.assertTrue(0 < r["five_percent"]["skill"] < 15)
        self.assertEqual(r["rate"]["I"], 0)
        self.assertTrue(0 < r["rate"]["skill"] < r["two_sigma"]["skill"] < 100)
        self.assertLess(abs(r["random"]["skill"]), 15)

    def test_disjoint_partition(self):
        def fields(groups):
            return [f for _, parts in groups for _, names in parts for f in names]
        self.assertCountEqual(fields(MEASUREMENT), TOL.keys())
        self.assertCountEqual(fields(INTERPRETATION), ["ritmo", "sinusal", *SETS])

    def test_blank_abstention_does_not_lower_blind_floor(self):
        pred = submission(self.gold, "perfect")
        const = submission(self.gold, "constant")
        a = profile(self.gold, pred, blank=submission(self.gold, "blank"),
                    constant=const, age_sex=const, min_gap=.01)
        b = profile(self.gold, pred, blank=const, constant=const, age_sex=const, min_gap=.01)
        self.assertEqual(a, b)
        self.assertGreater(a["robustness"], 0)

    def test_swapping_all_answers_inverts_structured_skill(self):
        gold = fixture(1)
        rows = oracle(gold)
        for r in rows:
            if r["id"].startswith("e"):
                r["resposta"] = gold[int(r["id"] == "e0_0")]["alvo"]
        out = evaluate(gold, rows, min_gap=0.01)
        self.assertEqual(out["M"], -100)
        self.assertEqual(out["views"]["HQ"]["contrasts"]["interpretation"]["skill"], -100)

    def test_views_are_weighted_once(self):
        gold = fixture(1)
        rows = oracle(gold)
        for r in rows:
            if r["vista"] == "N":
                r["resposta"] = {}
        out = evaluate(gold, rows, min_gap=0.01)
        self.assertEqual(out["M"], 75)
        self.assertEqual(out["views"]["N"]["coronary"]["coverage"], 0)

    def test_pair_integrity_and_fixed_support(self):
        gold = fixture(2)
        del gold[0]["alvo"]["fc_bpm"]
        out = score(gold, "perfect")
        self.assertEqual(out["masked_fields"], 1)
        self.assertEqual(out["skill"], 100)
        for field, value in (("patient", gold[1]["patient"]), ("age", 71),
                             ("sex", "M"), ("pair", "missing")):
            broken = deepcopy(gold)
            broken[0][field] = value
            with self.assertRaises(ValueError):
                score(broken, "constant")
        with self.assertRaises(ValueError):
            evaluate(gold, oracle(gold)[:-1], min_gap=0.01)
        with self.assertRaises(ValueError):
            score(gold[:-1], "perfect")

    def test_low_gap_does_not_reweight(self):
        gold = fixture(1)
        gold[1]["alvo"] = gold[0]["alvo"]
        with self.assertRaises(ValueError):
            score(gold, "perfect")
        with self.assertRaises(ValueError):
            normalized(.7, .6, 1., .999, min_gap=.01)

    def test_oracle_is_not_a_ceiling(self):
        # Targets 0 and 0.25, predictions -0.75 and 1.00 in tolerance units.
        u = lambda x: 2 ** (-(x ** 2))
        skill = normalized(u(.75), u(1), 1, u(.25), min_gap=.01)
        self.assertGreater(skill, 400)

    def test_joint_tests_and_missing_reader(self):
        roster = ["good", "one_failure", "missing", "incomplete"]
        good = dict.fromkeys(GATES, .01)
        out = holm_gates(roster, {
            "good": good, "one_failure": dict(good, skill=.2),
            "incomplete": {"constant": .001}
        })
        self.assertEqual(out["good"]["holm_p"], .04)
        self.assertEqual([k for k in roster if out[k]["passed"]], ["good"])
        with self.assertRaises(ValueError):
            holm_gates(roster, {"good": dict(good, blank=math.nan)})

    def test_inflation_reaches_composite(self):
        gold = fixture(1)
        for i in (0, 1):
            for field, tol in TOL.items():
                gold[i]["alvo"][field] = (3 + i * .25) * tol
        responses = deepcopy(oracle(gold))
        for r in responses:
            if r["id"].startswith("e"):
                sign = 1 if r["id"] == "e0_1" else -1
                # Clone the answer so an adjustment is local to one view.
                r["resposta"] = dict(r["resposta"])
                for field, tol in TOL.items():
                    r["resposta"][field] += sign * .75 * tol
        result = evaluate(gold, responses, min_gap=.01)
        self.assertAlmostEqual(result["skill"], 258.89325446)
        self.assertEqual(result["eligibility"], "not_assessed")

    def test_invalid_trio_and_duplicate_view_rejected(self):
        gold = fixture(1)
        rows = oracle(gold)
        with self.assertRaises(ValueError):
            evaluate(gold, rows[:-1] + [rows[0]], min_gap=.01)
        gold[-1]["alvo"] = {k: 1 / 3 for k in COR}
        with self.assertRaises(ValueError):
            score(gold, "perfect")
