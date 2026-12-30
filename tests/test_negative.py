from unittest import TestCase

from ecgathlon.protocolo import VIEWS
from scripts.negative_controls import generate, recall, resample


class NullControls(TestCase):
    def test_future_recall_positive_and_negative_controls(self):
        key = generate(48)
        answers = [
            dict(alias=r["alias"], answer=r["code"] if r["arm"] == "exposed" else None)
            for r in key
        ]
        x = recall(key, answers)
        self.assertEqual(x["exposed"]["hits"], 48)
        self.assertEqual(x["unexposed"]["hits"], 0)
        self.assertEqual(x["unexposed"]["valid"], 0)
        with self.assertRaises(ValueError):
            recall(key, answers[:-1])

    def test_random_c4(self):
        dev = [dict(case=k) for k in ("a", "b")]
        out = [
            dict(case=k, values=[60 + i, 95, 410, 12]) for i, k in enumerate(("a", "b"))
        ]
        targets = [dict(case=k) for k in ("x", "y", "z")]
        first = resample(dev, out, targets, "c4", 7)
        second = resample(dev[::-1], out, targets[::-1], "c4", 7)
        self.assertEqual(first, second)
        with self.assertRaises(ValueError):
            resample(dev, out, dev, "c4", 7)

    def test_random_events(self):
        dev = [dict(id="a", task="COR")]
        responses = [
            dict(
                id="a",
                vista=v,
                resposta={"sem_iam": 0.5, "iam_sem_omi": 0.25, "omi": 0.25},
            )
            for v in VIEWS
        ]
        targets = [dict(id="b", task="COR")]
        x = resample(dev, responses, targets, "events", 7)
        self.assertEqual(len(x), 4)
        self.assertTrue(
            all(r["id"] == "b" and r["resposta"] == responses[0]["resposta"] for r in x)
        )
