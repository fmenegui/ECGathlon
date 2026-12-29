import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from ecgathlon.c4.cli import run
from ecgathlon.c4.evaluation import decode, disjoint_pairs, evaluate, parse
from ecgathlon.c4.interventions import FACTORS, ink_hash, render, target
from ecgathlon.c4.metrics import MEAS, balanced
from ecgathlon.c4.panels import check_splits, panels, prepare, tiles
from ecgathlon.c4.reader import ACTION, GRAM, do_case
from ecgathlon.paper import make
from ecgathlon.protocolo import lines
from ecgathlon.runner import read_submission
from ecgathlon.synthetic import signal


def keys(n=6):
    return [
        dict(
            case=f"toy{i}",
            site="site",
            layout="B",
            codes=["a", "b"] if i % 2 else ["b", "a"],
            reference=[60 + 5 * i, 80 + 4 * i, 410 - 3 * i, 30 - i],
        )
        for i in range(n)
    ]


class Evaluation(TestCase):
    def setUp(self):
        self.rows = keys()
        self.y = np.array([r["reference"] for r in self.rows], float)

    def test_design_equivalence(self):
        rng = np.random.default_rng(43)
        self.rows[-2]["codes"] = self.rows[-1]["codes"] = ["c"]
        for _ in range(5):
            z = self.y + rng.normal(size=self.y.shape) * 6
            z[rng.random(z.shape) < 0.25] = np.nan
            s = evaluate(self.rows, z, bootstrap=32, permutations=32, curves=True)
            self.assertAlmostEqual(
                s["matched"]["C4"], balanced(z, self.y, [[0, 1, 2, 3], [4, 5]]).mean()
            )
            json.dumps(s, allow_nan=False)
            self.assertEqual(s["matched"]["pairs"], 7)

    def test_bound_and_omissions(self):
        z = self.y.copy()
        z[:, 1:] = np.nan
        s = evaluate(self.rows, z, bootstrap=0, permutations=0)
        self.assertAlmostEqual(s["matched"]["C4"], 0.625)
        self.assertAlmostEqual(s["matched"]["operational"], 0.25)
        self.assertEqual(s["absolute"]["M4"], 0)
        self.assertIsNone(s["absolute"]["fields"]["qrs_ms"]["mae"])
        for design in ("development", "disjoint"):
            s = evaluate(
                self.rows, z * np.nan, design=design, bootstrap=0, permutations=0
            )
            self.assertAlmostEqual(s["matched"]["operational"], 0)
            self.assertAlmostEqual(s["matched"]["C4"], 0.5)
            self.assertEqual(s["absolute"]["complete"], 0)
            json.dumps(s, allow_nan=False)

    def test_threshold_and_wrap(self):
        self.y[:, 3] = 179
        for r, v in zip(self.rows, self.y):
            r["reference"] = v.tolist()
        z = self.y + [5, 16, 24, 0]
        z[:, 3] = -166
        s = evaluate(self.rows, z, bootstrap=0, permutations=0, curves=True)
        self.assertEqual(s["absolute"]["M4"], 6)
        self.assertAlmostEqual(s["matched"]["oracle"], 0.875)
        z[1, 1] += 0.1
        self.assertEqual(evaluate(self.rows, z, design="disjoint")["absolute"]["M4"], 5)

    def test_singletons_and_remainders(self):
        self.rows[-1]["codes"] = ["single"]
        for design, n in [("development", 5), ("disjoint", 4)]:
            s = evaluate(self.rows, self.y, design=design, bootstrap=0, permutations=0)
            self.assertEqual(s["absolute"]["M4"], 6)
            self.assertEqual(s["matched"]["n"], n)
            self.assertEqual(s["excluded"], 6 - n)
        for i, r in enumerate(self.rows):
            r["codes"] = [str(i)]
        self.assertIsNone(evaluate(self.rows, self.y)["matched"])

    def test_pairs_and_order(self):
        self.rows[0]["site"] = "other"
        self.rows[1]["layout"] = "another"

        def pairs(rows):
            return [(rows[i]["case"], rows[j]["case"]) for i, j in disjoint_pairs(rows)]

        self.assertEqual(len(pairs(self.rows)), 2)
        self.assertEqual(pairs(self.rows), pairs(self.rows[::-1]))
        self.assertEqual(len({x for pair in pairs(self.rows) for x in pair}), 4)

    def test_invalid_reference_or_submission(self):
        ans = [dict(case=r["case"], values=r["reference"]) for r in self.rows]
        np.testing.assert_equal(decode(self.rows, ans[::-1], "values"), self.y)
        for bad in (ans[:-1], ans + ans[:1], ans[:-1] + ans[:1]):
            with self.assertRaises(ValueError):
                decode(self.rows, bad, "values")
        self.rows[0]["reference"][3] = 181
        with self.assertRaises(ValueError):
            evaluate(self.rows, self.y)

    def test_strict_model_contract(self):
        text = json.dumps(dict(zip(MEAS, [True, 0, 375, 181])))
        values = parse(dict(text=text, stop="stop"))
        np.testing.assert_equal(values, [np.nan, np.nan, 375, np.nan])
        for raw in (
            dict(text=text, stop="length"),
            dict(text='{"a":0}', stop="stop"),
            dict(text='{"hr_bpm":71,' + text[1:], stop="stop"),
        ):
            self.assertTrue(np.isnan(parse(raw)).all())


class Panels(TestCase):
    def test_blind_pipeline(self):
        with TemporaryDirectory() as name:
            p = Path(name)
            rows = keys(2)
            for i, r in enumerate(rows):
                r.update(patient=f"participant{i}", signal=f"s{i}.npz")
                np.savez(p / r["signal"], signal=signal(60 + 6 * i))
            lines(p / "roster", rows)
            self.assertEqual(prepare(p / "roster", p / "prepared"), 2)
            blind = p / "prepared/blind"
            self.assertEqual(len(list(blind.iterdir())), 9)
            self.assertTrue(
                all(
                    set(r) == {"case", "png_sha256"}
                    for r in json.loads((blind / "manifest.json").read_text())
                )
            )
            self.assertEqual(run(blind, p / "result"), 2)
            answers = read_submission(p / "result/predictions.jsonl")
            self.assertEqual(decode(rows, answers, "values").shape, (2, 4))
            next(blind.glob("*.png")).write_bytes(b"tamper")
            with self.assertRaises(ValueError):
                list(panels(blind))
            lines(p / "other", [dict(rows[0], case="different", patient="other")])
            with self.assertRaisesRegex(ValueError, "repeated signal"):
                check_splits(p / "roster", p / "other")
            lines(p / "other", [dict(rows[0], case="different")])
            with self.assertRaisesRegex(ValueError, "repeated patient"):
                check_splits(p / "roster", p / "other")

    def test_layout_and_interventions(self):
        x = signal(67)
        np.testing.assert_equal(make(x, "D"), make(signal(105), "D"))
        self.assertFalse(np.array_equal(make(x, "B"), make(x, "D")))
        self.assertEqual(len(FACTORS), 7)
        h = ink_hash(render(x, *FACTORS["base"]))
        self.assertEqual(h, ink_hash(render(x, *FACTORS["ruler_fast"])))
        self.assertNotEqual(h, ink_hash(render(x, *FACTORS["stretch_fast"])))
        y = [64, 90, 410, 15]
        np.testing.assert_equal(target(y, "ruler_fast"), [128, 45, 205, 15])
        np.testing.assert_equal(target(y, "paper_slow"), y)

    def test_model_isolation(self):
        calls = []

        def request(messages, grammar, limit):
            self.assertEqual(len(messages), 1)
            calls.append((messages, grammar, limit))
            return dict(text="B" if grammar == ACTION else "sentinel", stop="stop")

        do_case(request, tiles(signal()))
        self.assertEqual([x[1] for x in calls], [GRAM, ACTION, GRAM])
        self.assertNotIn("sentinel", json.dumps(calls[-1][0]))
        self.assertNotIn("sentinel", json.dumps(calls[1][0]))
        self.assertGreater(
            len(calls[2][0][0]["content"]), len(calls[0][0][0]["content"])
        )
