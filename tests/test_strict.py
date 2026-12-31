import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ecgathlon import strict
from ecgathlon.datasets import Dataset
from ecgathlon.protocolo import VIEWS
from ecgathlon.runner import run

COR = "NoMI=60 MI=30 OMI=10"
ECG = """HR=70 RR=857 Pdur=90 PR=140 QRS=80 QT=360 QTcF=379 Paxis=-30 QRSaxis=180 Taxis=-180
P=?
Q=?
R=1 2 3 4 5 6 7 8 9 10 11 12
S=-1 -2 -3 -4 -5 -6 -7 -8 -9 -10 -11 -12
T=?
J=?
Qdur=?
Rhythm=S Subtype=N
Ectopy=00 Conduction=0000000000 Morphology=0000000 STT=000000 Diagnosis=10000000000"""


class Strict(TestCase):
    def test_positive(self):
        status, pred = strict.inspect(ECG, "ECG", "M", "stop")
        self.assertEqual(status, "ok")
        self.assertEqual(pred["S_V6"], -0.12)
        self.assertEqual(pred["R_I"], 0.01)
        self.assertEqual(pred["eixo_t"], -180)
        self.assertEqual(pred["cinc"], ["NORM"])
        self.assertFalse(strict.uniform_amplitudes(pred))

    def test_all_coronary_triples(self):
        for a in range(101):
            for b in range(101-a):
                s = f"NoMI={a} MI={b} OMI={100-a-b}"
                status, pred = strict.inspect(s, "COR", "F", "stop")
                self.assertEqual(status, "ok")
                self.assertAlmostEqual(sum(pred.values()), 1)
        for bad in [COR+"!", COR+" OMI=10", "NoMI=0 MI=0 OMI=0",
                    "NoMI=101 MI=0 OMI=0",
                    "MI=30 NoMI=60 OMI=10", "NoMI=-1 MI=1 OMI=100"]:
            self.assertEqual(strict.inspect(bad, "COR", "M", "stop")[1], {})

    def test_corrupt(self):
        for a, b in [("HR=70", "HR=70 HR=70"), ("PR=140", "PR=0"),
                     ("=-180", "=-181"), ("=180", "=181"), ("12\nS=", "\nS="),
                     ("P=?", "P=1"), ("R=1 ", "R=0000 "), ("Ectopy=00", "Ectopy=01?"),
                     ("HR=70", "HR=70 bpm"), ("Rhythm=S", "Rhythm=A"),
                     ("QRS=80", "QRS=NaN"), ("Qdur=?", "Qdur=" + " ".join(["-1"]*12))]:
            with self.subTest(a=a, b=b):
                self.assertEqual(strict.inspect(ECG.replace(a,b), "ECG", "F", "stop")[1], {})
        for raw in [ECG+"\nexplanation", "Here is the ECG\n"+ECG, ECG[:-1], "", None]:
            self.assertEqual(strict.inspect(raw, "ECG", "F", "stop")[1], {})

    def test_no_partial_credit(self):
        for task, text in [("ECG", ECG), ("COR", COR)]:
            for reason in ["length", None, "content_filter"]:
                self.assertEqual(strict.inspect(text, task, "M", reason)[1], {})
            self.assertEqual(strict.inspect("?", task, "F", "stop"), ("abstain", {}))

    def test_constant(self):
        values = " ".join(["0"]*12)
        lines = ECG.splitlines()
        lines[1:7] = [k+"="+values for k in "PQRSTJ"]
        _, pred = strict.inspect("\n".join(lines), "ECG", "F", "stop")
        self.assertTrue(strict.uniform_amplitudes(pred))
        self.assertEqual(pred["R_V6"], 0)

    def test_wire(self):
        from ecgathlon.runner import http_reader
        data = Dataset("smoke", form="named-v2")
        with patch("requests.Session.post") as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"choices":[{"message":{"content":"?"},"finish_reason":"stop"}]}
            for item in data.items:
                q = data.request(item, next(iter(VIEWS)), 512)
                for mode in ["chat", "llama.cpp"]:
                    http_reader("http://127.0.0.1:8080/v1", "test", mode)(q)
                    body = post.call_args.kwargs["json"]
                    self.assertEqual("grammar" in body, mode=="llama.cpp")
                    self.assertEqual(body["max_tokens"], 64 if q.task=="COR" else 1024)
                    self.assertTrue(q.prompt.endswith(strict.CARD if q.task=="COR" else strict.PROMPT))
                    if mode=="llama.cpp":
                        self.assertEqual(body["grammar"], strict.grammar(q.task=="COR"))

    def test_gate_and_resume(self):
        data = Dataset("smoke", form="named-v2")
        for reason in ["length", "stop", "abstain"]:
            with TemporaryDirectory() as tmp, patch("ecgathlon.runner.http_reader") as reader:
                out = Path(tmp)
                def call(req):
                    if reason == "abstain":
                        return "?", {}, "stop"
                    return (COR if req.task == "COR" else ECG), {}, reason
                reader.return_value.side_effect = call
                def attempt():
                    run(data, out, model="mock", revision="v1", mode="llama.cpp")
                for _ in range(2):
                    attempt()
                self.assertEqual(json.loads((out/"run.json").read_text())["edge"], 0)
                pred = (out/"predictions.jsonl").read_text().splitlines()
                self.assertEqual(len(pred), 16)
                self.assertEqual(sum(bool(json.loads(x)["resposta"]) for x in pred),
                                 16 if reason == "stop" else 0)
                audit = json.loads((out/"format_audit.json").read_text())
                self.assertEqual(audit["total"], 16)
                self.assertEqual(audit["passed"], reason == "stop")
                self.assertEqual(audit["valid_fraction"], float(reason != "length"))
                self.assertEqual(reader.return_value.call_count, 16)
                log = out/"raw.jsonl"
                records = [json.loads(x) for x in log.read_text().splitlines()]
                records[0]["status"] = "tampered"
                log.write_text("".join(json.dumps(x)+"\n" for x in records))
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    attempt()

    def test_adjustments(self):
        for rhythm in "AF":
            raw = ECG.replace("Rhythm=S Subtype=N", f"Rhythm={rhythm} Subtype=?")
            status, pred = strict.inspect(raw, "ECG", "M", "stop")
            self.assertEqual(status, "pr_ignored")
            self.assertNotIn("pr_ms", pred)
            self.assertEqual(pred["pr"], "NA")
            self.assertEqual(pred["qrs_ms"], 80)
        for n in (1, 59, 61, 100):
            status, pred = strict.inspect(f"NoMI={n} MI=30 OMI=10", "COR", "F", "stop")
            self.assertEqual(status, "normalized_sum")
            self.assertAlmostEqual(pred["omi"], 10/(n+40))
