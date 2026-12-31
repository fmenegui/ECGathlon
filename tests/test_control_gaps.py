import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from ecgathlon.datasets import Dataset
from ecgathlon.placar import oracle
from ecgathlon.protocolo import lines, write


class ControlGaps(TestCase):
    def test_gaps(self):
        report = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                    "scripts/control_gaps.py"))["report"]
        data = Dataset("smoke")
        with TemporaryDirectory() as tmp:
            dirs = []
            for model in ("reader", "Constant", "AgeSex"):
                folder = Path(tmp) / model
                folder.mkdir()
                dirs.append(folder)
                write(folder / "run.json", dict(model=model, dataset=data.fingerprint, edge=0))
                rows = oracle(data.gold())
                if model != "reader":
                    for r in rows:
                        r["resposta"] = {}
                lines(folder / "predictions.jsonl", rows)
            out = report(data, *dirs)
            self.assertEqual(out["gains_pp"]["indice"]["IAM"]["above_50"], 50)
            self.assertEqual(out["gains_pp"]["indice"]["OMI"]["AgeSex"], 100)
            self.assertIsNone(out["specificity"]["HQ"]["measurements"])
            self.assertEqual(out["gains_pp"]["indice"]["IAM"]["intervals95"]["Constant"], [100, 100])
            with self.assertRaises(ValueError):
                report(data, dirs[0], dirs[2], dirs[1])

    def test_no_rate(self):
        swap = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "examples/swap.py"))["compute"]
        records = []
        for age in (40, 50):
            for rate in (60, 100):
                ref = dict(fc_bpm=rate, qrs_ms=80, qt_ms=400, eixo_qrs=45, cinc=["NORM"])
                records.append(dict(age=age, sex="M", task="ECG", reference=ref, prediction=ref))
        scores = swap(records)["measurements"]
        self.assertEqual(scores["mean_no_rate"]["gap"], 0)
        self.assertGreater(scores["mean"]["gap"], 24)

    def test_usage(self):
        from ecgathlon.runner import image_tokens
        self.assertIsNone(image_tokens({"prompt_tokens": 512}))
        self.assertEqual(image_tokens({"prompt_tokens_details": {"image_tokens": 37}}), 37)

    def test_template(self):
        import numpy as np
        from scripts.resolution_check_adaptive import centroid
        from ecgathlon.paper import make
        trials = []
        for value in (-.1, .1):
            page = make(np.full((12, 5000), value), "B")
            trials.append(centroid(page, 512)[0, 100:900].mean())
        self.assertLess(trials[0], 0)
        self.assertGreater(trials[1], 0)
