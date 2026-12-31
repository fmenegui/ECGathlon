import unittest
import cv2
import numpy as np

from ecgathlon.ablation import images, prompt
from ecgathlon.synthetic import signal
from scripts.rate_panel import gaps


class Ablation(unittest.TestCase):
    def test_lossless(self):
        def decode(b):
            return cv2.imdecode(np.frombuffer(b, np.uint8), 0)
        x = signal()
        page = decode(images(x, 0)[0])
        a,b,c,d = map(decode, images(x, "panels"))
        np.testing.assert_array_equal(page, np.block([[a,c],[b,d]]))

    def test_syntax(self):
        for key, block in [("R_V5", "late"), ("HR", "core")]:
            for arm in (key, block, "long_"+key, "full"):
                self.assertIn(key+"=", prompt(arm, 40, "F"))

    def test_rate_only(self):
        pairs = [(0,1),(2,3),(4,5)]
        gold = {i:dict(fc_bpm=60+i*10, qrs_ms=80, qt_ms=420-i*10,
                       eixo_qrs=30) for i in range(6)}
        results = gaps(pairs, gold)
        self.assertEqual(results["constant"]["mean_no_rate"][0], 0)
        self.assertGreater(results["rate_to_qt"]["qt_ms"][0], 0)
        self.assertEqual(results["rate_to_qt"],results["oracle"])

    def test_parser(self):
        from ecgathlon.ablation import parse, FULL
        self.assertEqual(parse("R_V5", "R_V5=100", "stop", "M")[1], {"R_V5": 1})
        self.assertEqual(parse("HR", "HR=75", "length", "M")[1], {})
        self.assertEqual(parse("core", "HR=75 QRS=90 QT=400 QRSaxis=181", "stop", "M")[1], {})
        import re
        text = re.sub("<[^>]*>", "?", FULL.split("TEMPLATE\n")[1]).replace("R_V5=?", "R_V5=100")
        self.assertEqual(parse("full", text, "stop", "F")[1]["R_V5"], 1)
