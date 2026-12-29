"""Check the fitted moments independently of the scaled optimization residual."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

from theoretical_4d import solve
from build_atlas import moment_residual, theoretical_weight_deviation


class Theoretical4DTests(unittest.TestCase):
    def test_density_and_moments(self):
        for dom, degree, count in (("tesseract", 2, 5), ("pentatope", 3, 9), ("tesseract", 5, 24)):
            with self.subTest(domain=dom, degree=degree):
                x, w = solve(dom == "pentatope", degree, count, 0)
                self.assertEqual(x.shape, (count, 4))
                self.assertTrue(np.all(w > 0))
                self.assertLess(theoretical_weight_deviation(dom, x, w), 1e-13)
                self.assertLess(moment_residual(dom, degree, x, w), 1e-12)

    def test_elimination_preserves_density_and_exactness(self):
        from reduce_theoretical_4d import reduce_nodes

        x, w = solve(True, 2, 7, 1)
        rule = dict(domain="pentatope", degree=2, nodes=x, weights=w)
        smaller, weights = reduce_nodes(rule, attempts=3, steps=1)
        self.assertEqual(len(weights), 6)
        self.assertLess(moment_residual("pentatope", 2, smaller, weights), 1e-12)
        self.assertLess(theoretical_weight_deviation("pentatope", smaller, weights), 1e-13)
