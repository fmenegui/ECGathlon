from pathlib import Path
from unittest import TestCase

from ecgathlon import named, protocol
from ecgathlon.datasets import Dataset
from ecgathlon.runner import plugin


class Forms(TestCase):
    def test_outputs(self):
        r = dict(tarefa="ECG", sexo="M")
        old = (
            ["74 810 90 150 110 430 400 40 70 10"]
            + [" ".join(["2"] * 12)] * 7
            + ["S N", "00 0000000000 0000000 000000 10000000000"]
        )

        def bind(a, b):
            return " ".join(k + "=" + v for k, v in zip(a, b.split()))

        new = (
            [bind(named.HEAD, old[0])]
            + [k + "=" + v for k, v in zip(named.LEADS, old[1:8])]
            + [bind(named.RHYTHM, old[8]), bind(named.LISTS, old[9])]
        )
        a = named.parse("\n".join(new), r)
        self.assertEqual(a, protocol.parse("\n".join(old), r))
        self.assertEqual(a["P_II"], 0.02)
        self.assertEqual(a["qrs_ms"], 110)
        self.assertEqual(named.parse("\n".join(old), r), {})
        self.assertEqual(named.parse("\n".join(new).replace("HR=", "QRS="), r), {})

    def test_trio(self):
        r = dict(tarefa="COR", sexo="M")
        self.assertEqual(
            named.parse("NoMI=12 MI=24 OMI=64", r), protocol.parse("12 24 64", r)
        )
        self.assertEqual(named.parse("?", r), {})
        self.assertEqual(named.parse("NoMI=0 MI=0 OMI=0", r), {})

    def test_input(self):
        x = Dataset("smoke")
        y = Dataset("smoke", "named")
        for r in x.items:
            a = x.request(r, "HQ", 512)
            b = y.request(r, "HQ", 512)
            self.assertEqual(a.png, b.png)
            self.assertEqual(a.max_tokens, b.max_tokens)
            self.assertNotEqual(a.prompt, b.prompt)

    def test_checklist(self):
        fn = plugin(Path(__file__).parents[1] / "examples/checklist.py", "compute")
        out = fn(
            [
                dict(
                    task="ECG",
                    reference=dict(eixo_qrs=-179, fc_bpm=70, cinc=["NORM"]),
                    prediction=dict(eixo_qrs=179, cinc=[]),
                )
            ]
        )
        self.assertEqual(out["eixo_qrs"]["full_credit"], 1)
        self.assertEqual(out["fc_bpm"]["answered"], 0)
        self.assertEqual(out["cinc"]["full_credit"], 0)
