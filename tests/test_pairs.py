import itertools
import unittest
from decimal import Decimal

import numpy as np

from ecgathlon.c4.metrics import (
    balanced,
    errors,
    exact_test,
    paired_balanced,
    sample_size,
)


class Escore(unittest.TestCase):
    def setUp(self):
        self.y = np.array(
            [
                [60.0, 80, 420, -178],
                [90.0, 110, 350, 160],
                [75.0, 95, 390, 1],
                [62.0, 105, 410, 85],
            ]
        )
        self.g = [[0, 1], [2, 3]]

    def test_const(self):
        z = np.tile(self.y[0], (4, 1))
        s = paired_balanced(z, self.y, self.g)
        self.assertEqual(s["estimate"], 0.5)
        self.assertEqual(s["p_one_sided"], 1)

    def test_full(self):
        z = paired_balanced(self.y, self.y, self.g)
        self.assertEqual(z["estimate"], 1)
        self.assertEqual(z["p_one_sided"], 0.25)
        self.assertEqual(z["coverage"], 1.0)

    def test_na(self):
        z = paired_balanced(self.y * np.nan, self.y, self.g)
        self.assertEqual(z["estimate"], 0.5)
        self.assertEqual(z["operational"], 0.0)
        self.assertEqual(z["p_one_sided"], 1.0)

    def test_flip(self):
        self.assertEqual(
            paired_balanced(self.y[[1, 0, 3, 2]], self.y, self.g)["estimate"], 0
        )

    def test_angle(self):
        a = np.array([1, 1, 1, 179.0])
        b = np.array([1, 1, 1, -175.0])
        self.assertAlmostEqual(errors(a, b)[3] * 15.0, 6.0)

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            paired_balanced(self.y, self.y, [[0, 1], [1, 3]])

    def test_equal(self):
        a = np.tile(self.y[0], (4, 1))
        self.assertEqual(paired_balanced(self.y, a, self.g)["estimate"], 0.5)

    def test_singletons(self):
        self.assertTrue(np.isnan(balanced(self.y, self.y, [[0], [1, 2, 3]])[0]))

    def test_coverage(self):
        z = np.tile(self.y[0], (4, 1))
        z[:, 0] = self.y[:, 0]
        self.assertAlmostEqual(paired_balanced(z, self.y, self.g)["estimate"], 0.625)
        z[:, 1:] = np.nan
        s = paired_balanced(z, self.y, self.g)
        self.assertEqual(s["estimate"], 0.625)
        self.assertEqual(s["coverage"], 0.25)
        self.assertEqual(s["operational"], 0.25)

    def test_repeated(self):
        z = np.stack([self.y, self.y, self.y], axis=1)
        self.assertEqual(paired_balanced(z, self.y, self.g)["p_one_sided"], 0.25)

    def test_exact(self):
        for u in [16, 48]:
            for k in [
                [0, 1, 2, 3, 4, 5, u // 2, u],
                [u // 2] * 5,
                [u] * 8,
                [3, u - 3, 1, 1, 6],
            ]:
                p = np.mean(
                    [
                        sum(w) >= sum(k)
                        for w in itertools.product(*[(x, u - x) for x in k])
                    ]
                )
                self.assertEqual(exact_test(k, u), p)

    def test_ref_random(self):
        rng = np.random.default_rng(1089)
        for _ in range(60):
            y = self.y.copy()
            z = y + rng.normal(size=(4, 4)) * 4
            z[:, 3] = np.clip(z[:, 3], -180, 180)
            z[rng.random((4, 4)) < 0.2] = np.nan
            self.assertAlmostEqual(
                np.mean(balanced(z, y, self.g)),
                paired_balanced(z, y, self.g)["estimate"],
            )

    def test_tiny_p(self):
        self.assertGreater(Decimal(exact_test([16] * 1800, 16)), 0)

    def test_n(self):
        self.assertEqual(sample_size()["hoeffding_pairs"], 1800)
        self.assertEqual(sample_size()["normal_pairs"], 619)


if __name__ == "__main__":
    unittest.main(verbosity=2)
