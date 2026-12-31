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
            with self.assertRaises(ValueError):
                report(data, dirs[0], dirs[2], dirs[1])
