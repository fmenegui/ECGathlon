import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from ecgathlon.cli import main
from ecgathlon.datasets import Dataset
from ecgathlon.paired import compare
from ecgathlon.placar import oracle


class Comparisons(TestCase):
    def test_zero_and_reverse(self):
        d = Dataset("smoke")
        r = oracle(d.gold())
        with TemporaryDirectory() as td:
            s = compare(d, r, r[::-1], td, 50)
            self.assertTrue(
                all(
                    a == [0] * 3
                    for v in s["differences"].values()
                    for a in v.values()
                    if a
                )
            )
            self.assertEqual(s["first"], s["second"])
            self.assertEqual(
                len((Path(td) / "paired.csv").read_text().splitlines()), 56
            )

    def test_paired_gap(self):
        d = Dataset("smoke")
        r = oracle(d.gold())
        m = [dict(row, resposta={}) for row in r]
        with TemporaryDirectory() as td:
            a = compare(d, r, m, td, 32)
            self.assertEqual(a["differences"]["indice"]["geral"], [100] * 3)
            self.assertRaises(ValueError, compare, d, r, m[:-1], td, 0)
            self.assertEqual(
                compare(d, m, r, td, 0)["differences"]["indice"]["geral"], [-100]
            )

    def test_named_schema(self):
        with redirect_stdout(io.StringIO()) as out:
            main(["schema", "--form", "named"])
        spec = json.loads(out.getvalue())
        self.assertIn("NoMI=", spec["coronary_prompt"])
        self.assertIn("HR=", spec["structured_grammar"])

    def test_blind_modified(self):
        with TemporaryDirectory() as td:
            d = Dataset("smoke")
            folder = Path(td) / "blind"
            d.export(folder)
            p = folder / "dataset.json"
            metadata = json.loads(p.read_text())
            metadata.update(blind_digest="tampered")
            p.write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                Dataset(folder)


class Cards(TestCase):
    def test_card_and_mixed_split(self):
        from ecgathlon.reports import page, report
        from ecgathlon.runner import score

        with TemporaryDirectory() as temp:
            d = Dataset("smoke")
            s = score(d, oracle(d.gold()), temp, bootstrap=0)
            p = Path(temp) / "comparison.html"
            self.assertIn("100.00", (Path(temp) / "scorecard.html").read_text())
            report(["Test <id>=" + temp], p)
            self.assertIn("Test &lt;id&gt;", p.read_text())
            self.assertRaises(ValueError, page, dict(a=s, b=dict(s, split="test")), p)
            self.assertRaises(ValueError, report, ["a=" + temp, "a=" + temp], p)


class Both(TestCase):
    def test_full_flow(self):
        import zipfile

        adapter = Path(__file__).resolve().parents[1] / "examples/reader.py"
        with TemporaryDirectory() as folder:
            args = [
                "run",
                "--model",
                "constant",
                "--track",
                "control",
                "--adapter",
                str(adapter),
                "--workers",
                "3",
                "--form",
                "both",
                "--bootstrap",
                "10",
                "--out",
            ]
            p = Path(folder) / "first"
            main(args + [str(p)])
            self.assertTrue((p / "comparison.html").exists())
            self.assertEqual(
                json.loads((p / "paired.json").read_text())["differences"]["indice"][
                    "geral"
                ],
                [0] * 3,
            )
            home = Path(folder) / "blind"
            main(args + [str(home), "--blind"])
            self.assertFalse((home / "comparison.html").exists())
            for form in ["positional", "named"]:
                with zipfile.ZipFile(home / form / "submission.zip") as z:
                    self.assertEqual(
                        sorted(z.namelist()), ["predictions.jsonl", "run.json"]
                    )
                    self.assertEqual(json.loads(z.read("run.json"))["form"], form)
                    self.assertEqual(len(z.read("predictions.jsonl").splitlines()), 16)


class Specificity(TestCase):
    def test_swap(self):
        from ecgathlon.runner import plugin

        fn = plugin(Path(__file__).resolve().parents[1] / "examples/swap.py", "compute")
        a = dict(fc_bpm=60, qrs_ms=82, qt_ms=420, eixo_qrs=80, cinc=["NORM"])
        b = dict(fc_bpm=90, qrs_ms=120, qt_ms=480, eixo_qrs=-80, cinc=["NORM"])
        records = [
            dict(task="ECG", age=age, sex="F", reference=y, prediction=y)
            for y, age in [(a, 52), (b, 52), (b, 80)]
        ]
        result = fn(records)
        self.assertEqual(
            (result["n"], result["groups"], result["singletons"]), (2, 1, 1)
        )
        self.assertGreater(result["measurements"]["mean"]["gap"], 95)
        records[0]["prediction"] = b
        self.assertEqual(fn(records)["measurements"]["mean"]["gap"], 0)
        records[1]["prediction"] = a
        self.assertLess(fn(records)["measurements"]["mean"]["gap"], -95)
        self.assertIsNone(fn(records[:1])["measurements"])
