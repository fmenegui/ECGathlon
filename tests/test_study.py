"""Test with artificial drawings and mocked transports only."""

import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import requests
from ecgathlon.c4 import reader
from ecgathlon.c4.adjudication import review
from ecgathlon.c4.analysis import analyze, contrast
from ecgathlon.c4.evaluation import disjoint_pairs, references
from ecgathlon.c4.lock import (
    ARTIFACTS,
    MODEL_FIELDS,
    build,
    hashfile,
    read,
    ready,
    template,
    valid_config,
)
from ecgathlon.c4.metrics import exact_test
from ecgathlon.c4.study import collect, execute, score
from ecgathlon.protocolo import lines
from ecgathlon.synthetic import signal


def example(n=5):
    return [
        dict(
            case=f"toy{i}",
            site="site",
            patient=f"p{i}",
            device="abc",
            layout="B",
            codes=["NORM"],
            reference=[60 + i, 90 + 2 * i, 395 + i, 179 - i],
            age_band="unknown",
            recorded_sex="unknown",
        )
        for i in range(n)
    ]


class Statistics(TestCase):
    def test_inference_held_by_default(self):
        rows = example()
        z = references(rows)
        out = analyze(rows, z, optical=z)
        self.assertEqual(
            (out["matched"]["pairs"], out["excluded"], out["absolute"]["M4"]), (2, 1, 5)
        )
        self.assertNotIn("p_one_sided", out["matched"])
        self.assertNotIn(
            "descriptive_percentile_95", out["controls"]["model_minus_optical"]
        )
        self.assertEqual(out["controls"]["abstention"]["operational"], 0)
        self.assertEqual(out["controls"]["constant"]["C4"], 0.5)
        self.assertEqual(out["sensitivity"]["omit_one_site"]["site"]["pairs"], 0)

    def test_transport_rule_and_assumptions(self):
        rows = example(20)
        z = references(rows)
        for failures, reviewed, expected in [
            (0, False, False),
            (1, True, True),
            (2, True, False),
        ]:
            result = analyze(rows, z, failures, assumptions=reviewed, study=True)
            self.assertEqual("p_one_sided" in result["matched"], expected)
            self.assertEqual("ci95_hoeffding" in result["matched"], expected)

    def test_same_pairs_same_reader(self):
        rows = example(10)
        z = references(rows)
        p = disjoint_pairs(rows)
        self.assertEqual(contrast(z, z, z, p)["descriptive_percentile_95"], [0, 0])

    def test_wrapping_bias_and_sources(self):
        rows = example()
        for r in rows:
            r["source_vectors"] = [r["reference"]] * 2
        z = references(rows)
        z[0, 3] = -179
        z[1:, 3] = np.nan
        out = analyze(rows, z)
        axis = out["absolute"]["fields"]["axis_deg"]
        self.assertEqual(axis["mean_signed_error"], 2)
        self.assertEqual(axis["missing"], 4)
        self.assertEqual(out["sensitivity"]["source_1"], out["sensitivity"]["source_2"])

    def test_degenerate_exact_swaps(self):
        rng = np.random.default_rng(7)
        for n in range(1, 7):
            for _ in range(25):
                k = rng.integers(0, 17, size=n)
                events = sum(
                    sum(x if u else 16 - x for x, u in zip(k, mask)) >= sum(k)
                    for mask in itertools.product((0, 1), repeat=n)
                )
                self.assertEqual(exact_test(k, 16), events / (2**n))


class Transport(TestCase):
    def test_direct_only(self):
        req = Mock(return_value=dict(text="", stop="length"))
        with patch.object(reader, "content_from_tool", side_effect=AssertionError):
            _, attempts, loss = collect([b""] * 4, req)
        req.assert_called_once()
        payload, grammar, limit = req.call_args.args
        self.assertEqual((grammar, limit), (reader.GRAM, 58))
        self.assertEqual(
            ([v["role"] for v in payload], len(payload[0]["content"])), (["user"], 6)
        )
        self.assertEqual((len(attempts), loss), (1, False))

    def test_transport_repeat_and_terminal_failure(self):
        answer = dict(text="invalid", stop="stop")
        for final, loss in [(answer, False), (requests.Timeout(), True)]:
            req = Mock(side_effect=[requests.ConnectionError(), final])
            v, log, bad = collect([b""] * 4, req)
            self.assertEqual((bad, len(log)), (loss, 2))
            self.assertEqual(v["stop"], "transport_loss" if loss else "stop")

    def test_local_transport_records_raw(self):
        req = reader.local_reader(8899, "test", cache=False, audited=True)
        response = Mock(status_code=200, content=b"bad reply")
        response.json.side_effect = ValueError
        with patch("requests.Session.post", return_value=response) as send:
            v, attempts, bad = collect([b"x"] * 4, req)
        self.assertEqual((len(attempts), v["raw"], bad), (1, "bad reply", False))
        self.assertFalse(send.call_args.kwargs["allow_redirects"])
        self.assertFalse(send.call_args.kwargs["json"]["cache_prompt"])
        self.assertEqual(
            send.call_args.args[0], "http://127.0.0.1:8899/v1/chat/completions"
        )

    def test_preregistration_requires_receipt(self):
        cfg = template()
        with self.assertRaises(ValueError):
            valid_config(cfg)
        for field in MODEL_FIELDS:
            cfg[field] = "test"
        for field in ARTIFACTS:
            cfg[field] = "a" * 64
        cfg.update(
            revision="a" * 40,
            mode="registered",
            isolated=True,
            source_terms_checked=True,
            context_verified=True,
        )
        with self.assertRaises(ValueError):
            valid_config(cfg)
        cfg["registration_sha256"] = "a" * 64
        valid_config(cfg)
        cfg["assumptions_supported"] = True
        with self.assertRaises(ValueError):
            valid_config(cfg)


class Handoff(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        rows = example(3)
        for i, r in enumerate(rows):
            r["signal"] = str(i) + ".npz"
            np.savez(cls.root / r["signal"], signal=signal(60 + i * 5))
        cls.roster = cls.root / "roster.jsonl"
        lines(cls.roster, rows)
        cls.panel = cls.root / "panel"
        cls.blind = cls.panel / "blind"
        build(cls.roster, cls.panel)
        cls.plan = cls.root / "plan.json"
        cls.anchor = ready(cls.panel, dict(mode="dry"), cls.plan)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_blind_no_source(self):
        manifest = read(self.blind / "manifest.json")
        self.assertEqual(
            [m["case"] for m in manifest], ["e000000", "e000001", "e000002"]
        )
        self.assertTrue(all(set(m) == {"case", "png_sha256"} for m in manifest))
        self.assertNotIn("toy", self.plan.read_text())

    def test_no_wave_equal_pixels(self):
        dst = self.root / "negative"
        build(self.roster, dst, blank=True)
        manifest = read(dst / "blind/manifest.json")
        self.assertEqual(len({tuple(m["png_sha256"]) for m in manifest}), 1)

    def test_manifest_and_key_commitment(self):
        with self.assertRaises(ValueError):
            execute(self.blind, self.plan, "bad", self.root / "invalid")
        for p in (self.blind / "manifest.json", self.panel / "private/key.json"):
            old = p.read_bytes()
            try:
                p.write_bytes(old + b" ")
                with self.assertRaises(ValueError):
                    ready(self.panel, dict(mode="dry"), self.root / "bad")
            finally:
                p.write_bytes(old)
        extra = self.blind / "unwanted.json"
        extra.write_text("{}")
        try:
            with self.assertRaises(ValueError):
                execute(self.blind, self.plan, self.anchor, self.root / "unexpected")
        finally:
            extra.unlink()

    def test_complete_rehearsal_and_modified_returns(self):
        folder = self.root / "run"
        seal = execute(self.blind, self.plan, self.anchor, folder)
        report = score(self.panel, self.plan, self.anchor, folder, seal)
        self.assertEqual(report["matched"]["C4"], 0.5)
        self.assertEqual(report["absolute"]["n"], 3)
        self.assertFalse(report["inference_released"])
        with self.assertRaises(FileExistsError):
            execute(self.blind, self.plan, self.anchor, folder)
        with (folder / "answers.jsonl").open("a") as f:
            print("{}", file=f)
        with self.assertRaises(ValueError):
            score(self.panel, self.plan, self.anchor, folder, seal)

    def test_exploratory_mock_end_to_end(self):
        binary = self.root / "fixture"
        binary.write_text("inert test artifact")
        cfg = template()
        cfg.update({k: "local" for k in MODEL_FIELDS})
        cfg.update({k: hashfile(binary) for k in ARTIFACTS})
        cfg.update(
            revision="1" * 40,
            isolated=True,
            context_verified=True,
            source_terms_checked=True,
        )
        plan = self.root / "explore.json"
        anchor = ready(self.panel, cfg, plan)
        folder = self.root / "explore"
        with self.assertRaises(ValueError):
            execute(self.blind, plan, anchor, folder, port=1, binaries={})
        req = Mock(
            return_value=dict(
                stop="stop",
                text='{"hr_bpm":70,"qrs_ms":90,"qt_ms":400,"axis_deg":30}',
                served="local",
            )
        )
        with patch.object(reader, "local_reader", return_value=req):
            seal = execute(
                self.blind,
                plan,
                anchor,
                folder,
                port=1,
                binaries={
                    k: binary for k in ("weights", "engine", "projector", "template")
                },
            )
        self.assertEqual(req.call_count, 3)
        result = score(self.panel, plan, anchor, folder, seal)
        self.assertIn("optical", result["controls"])
        self.assertFalse(result["inference_released"])

    def test_clinician_disputes(self):
        manifest = self.blind / "manifest.json"
        files = [self.root / f"form{j}.jsonl" for j in range(3)]
        for j, p in enumerate(files):
            lines(
                p,
                [
                    dict(
                        reader=f"r{j}",
                        case=r["case"],
                        values=[
                            65 + 10 * j * (i == 0),
                            80,
                            400,
                            179 if j == 0 else -179,
                        ],
                        reason=None,
                    )
                    for i, r in enumerate(read(manifest))
                    if j != 2 or i == 0
                ],
            )
        with self.assertRaises(ValueError):
            review(manifest, files[0], files[0], self.root / "bad-review")
        report = review(manifest, *files[:2], self.root / "assessment", third=files[2])
        self.assertEqual((report["review_count"], report["remaining"]), (1, 0))
        self.assertEqual(report["fields"]["axis_deg"]["mean_absolute_difference"], 2)


class NearDuplicates(TestCase):
    def test_shift_and_gain(self):
        from ecgathlon.c4.duplicates import candidates, fingerprint

        rng = np.random.default_rng(5)
        x = rng.normal(size=(12, 5000))
        bank = np.stack(
            [
                fingerprint(x),
                fingerprint(x * 1.7 + 0.3),
                fingerprint(rng.normal(size=x.shape)),
            ]
        )
        self.assertEqual([(i, j) for i, j, _ in candidates(bank, block=1)], [(0, 1)])
        with self.assertRaises(ValueError):
            fingerprint(np.zeros_like(x))
