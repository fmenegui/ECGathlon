import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from ecgathlon.planning import cp_size, hoeffding, prob_at
from ecgathlon.synthetic import signal


class Planning(TestCase):
    def test_planning(self):
        n, w = cp_size(0.10, 0.05)
        self.assertEqual(n, 104)
        self.assertLessEqual(w, 0.20)
        self.assertEqual(hoeffding(0.05, 1), 738)
        self.assertTrue(0 <= prob_at(80, 0.10, 0.3) <= 1)


@skipUnless(
    all(find_spec(m) for m in ("pandas", "sklearn", "PIL")), "install .[research]"
)
class Extensions(TestCase):
    def test_controls(self):
        from ecgathlon.controls import build
        from ecgathlon.datasets import Dataset
        from ecgathlon.placar import accept

        d = Dataset()
        for kind in ("Constant", "ExtraTrees", "MLP-4", "MLP-HQ", "AgeSex"):
            reader = build(d, kind)
            for item in d.items:
                pred = reader(d.request(item, "HQ", 0))
                self.assertEqual(accept(pred, item["task"]), pred)

    def test_data_mapping(self):
        from ecgathlon.referencia import cinc

        self.assertEqual(
            cinc(["AFIB"], ["MI"], ["acute"], {"acute"}), ["Acute MI", "AFIB/AFL"]
        )
        self.assertEqual(cinc([], ["HYP"], [], set()), ["HYP"])

    def test_age_and_pair(self):
        from ecgathlon.prediction.pack import pack
        from ecgathlon.prediction.run_local import run
        from ecgathlon.prediction.score import evaluate, index
        from ecgathlon.prediction.score_pair import evaluate_pair

        with TemporaryDirectory() as temp:
            for paired in (False, True):
                folder = Path(temp) / str(paired)
                inputs = (
                    [(signal(73), signal(90))]
                    if paired
                    else [(signal(), 60, "F", "primary")]
                )
                pack(inputs, folder, paired=paired)
                f = folder / "answers"
                fn = lambda imgs, prompt: json.dumps(
                    {"p_A": 0.5} if paired else {"age": 65, "p_f": 0.7}
                )
                mode = "reverse" if paired else "blank"
                self.assertEqual(
                    run(folder / "blind.zip", f, mode=mode, test_fn=fn)["n"], 1
                )
                keys, pred = index(folder / "key.jsonl"), index(f)
                if paired:
                    self.assertEqual(evaluate_pair(keys, pred)["ties_or_abstention"], 1)
                else:
                    self.assertEqual(evaluate(keys, pred)["primary"]["age"]["mae"], 5)

    def test_labels(self):
        from ecgathlon.prediction.mimic import flag

        self.assertTrue(flag(["Normal sinus rhythm"])[0])
        self.assertFalse(flag(["Possible atrial fibrillation"])[1])
        self.assertTrue(flag(["Atrial fibrillation"])[1])

    def test_extension_cohort(self):
        import pandas as pd

        from ecgathlon.prediction.next_pairs import select

        with TemporaryDirectory() as temp:
            rows = []
            for person in range(2):
                for visit in range(2):
                    rows.append(
                        dict(
                            patient_id=person,
                            ecg_id=person * 2 + visit,
                            age=50 + person,
                            sex=1,
                            report="",
                            validated_by_human=True,
                            recording_date=f"2000-0{1 + visit}-01",
                            scp_codes="{'AFIB':100}"
                            if person and visit
                            else "{'SR':100}",
                        )
                    )
            p = Path(temp) / "metadata.csv"
            pd.DataFrame(rows).to_csv(p, index=False)
            self.assertEqual(len(select(p, [])[0]), 1)
            with self.assertRaises(ValueError):
                select(p, [1])


class Cohorts(TestCase):
    def test_sampling(self):
        from ecgathlon.cohorts import dev100

        rows = [
            dict(case=f"c{i}", patient=f"p{i}", codes=["NORM"] if i < 30 else ["A"])
            for i in range(112)
        ]
        a = dev100(rows, seed="example")
        self.assertEqual(a, dev100(rows[::-1], seed="example"))
        self.assertEqual(len(a), 100)
        self.assertEqual(sum(r["codes"] == ["NORM"] for r in a), 24)
        with self.assertRaises(ValueError):
            dev100(rows[:100], seed="example")

    def test_external_alignment(self):
        from types import SimpleNamespace

        from ecgathlon.cohorts import ludb_targets

        lead = SimpleNamespace(
            sample=[50, 70, 100, 550, 570, 600], symbol=["(", "N", ")"] * 2
        )
        empty = SimpleNamespace(sample=[], symbol=[])
        self.assertEqual(
            ludb_targets([lead] * 8 + [empty] * 4), dict(fc_bpm=60, qrs_ms=100)
        )
        self.assertEqual(ludb_targets([lead] * 7 + [empty] * 5), {})
