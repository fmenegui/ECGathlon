import json
import runpy
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import numpy as np

from ecgathlon.cli import sanity
from ecgathlon.datasets import Dataset
from ecgathlon.placar import oracle
from ecgathlon.protocolo import VIEWS, lines, rows
from ecgathlon.runner import http_reader, read_submission, run, score, validate
from ecgathlon.synthetic import signal

E = Path(__file__).resolve().parents[1] / "examples"


class SDK(TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)
        self.d = Dataset("smoke")

    def test_synthetic_replay(self):
        p = oracle(self.d.gold())
        lines(self.tmp / "replay.jsonl", p)
        s = score(
            self.d, read_submission(self.tmp / "replay.jsonl"), self.tmp, bootstrap=20
        )
        self.assertEqual(s["placar"]["indice"]["geral"], [100] * 3)
        self.assertEqual(self.d.split, "synthetic")

    def test_oracle(self):
        d = Dataset("smoke")
        s = score(
            d,
            oracle(d.gold()),
            self.tmp,
            bootstrap=0,
            metrics=[E / "joint.py", E / "mae.py"],
        )
        self.assertEqual(s["placar"]["indice"]["geral"], [100])
        self.assertEqual(s["extensions"]["mae"]["views"]["R"]["mae_ms"], 0)
        self.assertEqual(s["extensions"]["joint"]["views"]["HQ"]["fraction"], 1.0)

    def test_hard_failure(self):
        p = oracle(self.d.gold())
        for bad in [
            p[:-1],
            p + [p[0]],
            p[:-1] + [p[0]],
            p[:-1] + [dict(p[-1], vista="extra")],
            p[:-1] + [dict(p[-1], resposta={"typo": 1})],
        ]:
            with self.assertRaises(ValueError):
                validate(self.d, bad)

    def test_unscored_transport(self):
        with self.assertRaises(RuntimeError):
            run(
                self.d,
                self.tmp,
                predict=lambda q: (_ for _ in ()).throw(
                    RuntimeError("failed transport")
                ),
                model="failure",
                revision="1",
            )
        self.assertFalse((self.tmp / "predictions.jsonl").exists())

    def test_id_hidden_and_resume(self):
        def f(q):
            self.assertEqual(
                set(q.__dict__),
                {"age", "sex", "png", "task", "prompt", "grammar", "max_tokens"},
            )
            self.assertTrue(q.png.startswith(b"\x89PNG"))
            self.assertIn(str(q.age), q.prompt)
            self.assertNotIn("bloco", q.prompt)
            return sanity(q)

        p = run(self.d, self.tmp, predict=f, model="name", revision="abc")
        self.assertEqual(len(p), 16)

        def fail(q):
            raise RuntimeError()

        p2 = run(self.d, self.tmp, predict=fail, model="name", revision="abc")
        self.assertEqual(p, p2)
        with self.assertRaises(ValueError):
            run(self.d, self.tmp, predict=f, model="name", revision="abc", edge=1024)

    def test_abstention(self):
        p = [dict(r, resposta={}) for r in oracle(self.d.gold())]
        s = score(self.d, p, self.tmp, bootstrap=0)
        self.assertEqual(s["placar"]["HQ"]["geral"], [0])

    def test_blind(self):
        self.d.export(self.tmp / "inputs")
        b = Dataset(self.tmp / "inputs")
        self.assertFalse(b.has_key())
        self.assertFalse(list(b.root.rglob("*.npz")))
        with self.assertRaises(ValueError):
            b.gold()
        for a, k in zip(b.items, self.d.items):
            for view in VIEWS:
                self.assertEqual(b.request(a, view, 512), self.d.request(k, view, 512))

    def test_custom(self):
        data = self.tmp / "test.csv"
        root = self.tmp / "external"
        records = [dict(age=48, sex="M"), dict(age=58, sex="F")]
        with data.open("w") as f:
            f.write("id,patient,age,sex,image,fc_bpm,qrs_ms\n")
            for j, r in enumerate(records):
                np.savez(self.tmp / f"{j}.npz", signal=signal(60 + 10 * j))
                f.write(f"x{j},case{j},{r['age']},{r['sex']},{j}.npz,73,94\n")
        conv = runpy.run_path(str(E / "new_dataset.py"))["convert"]
        conv(data, root)
        b = Dataset(root)
        p = run(b, self.tmp / "r", model="reader", adapter=E / "reader.py")
        s = score(b, p, self.tmp / "r", metrics=[E / "mae.py"], bootstrap=0)
        self.assertIsNone(s["placar"]["HQ"]["geral"])
        self.assertEqual(s["extensions"]["mae"]["views"]["RN"]["mae_ms"], 4)
        data.write_text(data.read_text().replace("case1", "case0"))
        with self.assertRaises(ValueError):
            conv(data, self.tmp / "bad")

    def test_no_cloud(self):
        with self.assertRaises(ValueError):
            http_reader("https://example.org", "model", "chat")

    def test_no_answer_key(self):
        t = self.tmp / "blind"
        self.d.export(t)
        items = rows(t / "items.jsonl")
        items[0]["alvo"] = {}
        lines(t / "items.jsonl", items)
        with self.assertRaises(ValueError):
            Dataset(t)

    def test_strict_json(self):
        p = self.tmp / "bad"
        for s in ['{"a": 1,"a": 2}', '{"x":NaN}']:
            p.write_text(s)
            with self.assertRaises(ValueError):
                read_submission(p)

    def test_mock_endpoint(self):
        messages = []

        class Server(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                job = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages.append(job)
                content = job["messages"][0]["content"]
                output = "10 40 50" if "myocardial" in content[0]["text"] else "?"
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    json.dumps({"choices": [{"message": {"content": output}}]}).encode()
                )

        s = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            a = run(
                self.d,
                self.tmp,
                model="local",
                endpoint=f"http://127.0.0.1:{s.server_port}/v1",
                mode="llama.cpp",
                workers=2,
            )
        finally:
            s.shutdown()
            s.server_close()
        self.assertEqual(len(messages), 16)
        self.assertEqual(sum(q["resposta"].get("omi") == 0.5 for q in a), 12)
        for r in messages:
            self.assertNotIn("id", r)
            self.assertEqual(r["temperature"], 0)
            self.assertIn("grammar", r)
            self.assertTrue(
                r["messages"][0]["content"][1]["image_url"]["url"].startswith(
                    "data:image/png;base64,"
                )
            )


if __name__ == "__main__":
    main()
