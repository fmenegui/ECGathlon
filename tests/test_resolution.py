import unittest
import numpy as np
from ecgathlon.synthetic import signal
from ecgathlon.c4 import resolution as r


def case():
    return dict(axis_minus=dict(axis_deg=160), axis_plus=dict(axis_deg=-140),
                qrs_minus=dict(qrs_ms=80), qrs_plus=dict(qrs_ms=112))


class Resolution(unittest.TestCase):
    def test_control(self):
        x = signal()
        panels, clipped = r.render(x, "zoom")
        self.assertEqual(clipped, 0)
        self.assertEqual([p.shape for p in panels], [(1632,1120)]*4)
        rec = r.recover_zoom(panels)
        self.assertLess(np.mean(abs(rec-x[:,r.WINDOW])), .01)
        self.assertIsNotNone(r.measure(rec, True)["qrs_ms"])

    def test_spacing(self):
        x = np.zeros((12,5000))
        x[0, 2200:2210] = .5
        x[1, 2208:2218] = .5
        y = r.recover_zoom(r.render(x, "zoom")[0])
        idx = np.arange(y.shape[1])
        center = [np.average(idx, weights=np.maximum(z-.1, 0)) for z in y[:2]]
        self.assertAlmostEqual((center[1]-center[0])*.8, 6.4, delta=.3)

    def test_summary(self):
        cases = [case() for _ in range(10)]
        self.assertEqual(r.summarize(cases)["joint"], 10)
        cases[0]["axis_plus"] = {}
        cases[1]["qrs_plus"]["qrs_ms"] = 48
        s = r.summarize(cases)
        self.assertEqual(s["joint"], 8)
        self.assertEqual(s["axis_deg"]["mean"], .9)
        self.assertEqual(s["qrs_ms"]["mirrored"], 1)
        self.assertEqual(s["qrs_ms"]["mean"], .8)
        cases[2]["axis_minus"]["axis_deg"] = True
        self.assertFalse(r.summarize(cases)["qualifies"])
        with self.assertRaises(ValueError):
            r.summarize(cases[:-1])

    def test_decision(self):
        yes = dict(qualifies=True)
        no = dict(qualifies=False)
        both = dict(full=yes, zoom=yes)
        self.assertEqual(r.decide(both, []), "pending")
        self.assertEqual(r.decide(both, [both,both]), "full")
        self.assertEqual(r.decide(both, [both,dict(full=no,zoom=yes)]), "zoom")
        self.assertEqual(r.decide(both, [both,dict(full=no,zoom=no)]), "revisit")

    def test_blind_order(self):
        jobs = r.order()
        self.assertEqual(len(set(jobs)),80)
        perfect = [dict(qrs_ms=112 if k=="qrs_plus" else 80,
                        axis_deg=-140 if k=="axis_plus" else 160) for i,k,f in jobs]
        scores = r.score_offline(perfect)
        self.assertEqual(scores["zoom"]["joint"],10)
        self.assertEqual(r.score_offline([{}]*80)["full"]["joint"],0)
        with self.assertRaises(ValueError):
            r.score_offline(perfect[:-1])
        self.assertEqual(r.decide(dict(scores,clipped_zoom_leads=1),[scores,scores]),"revisit")
