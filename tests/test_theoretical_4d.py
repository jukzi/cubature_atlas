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

    def test_tesseract_density_derivative(self):
        from tesseract_density_fit import system

        # Include mixed powers and verify the weight-normalization term.
        theta = np.random.default_rng(431).uniform(.2, 2.9, (7, 4))
        indices = np.array([[0, 0, 0, 1], [2, 0, 1, 0], [1, 1, 1, 1]])
        direction = np.cos(theta)
        _, jac = system(theta, indices, True)
        delta = 1e-6 * direction
        plus = system(theta + delta, indices, False)[0]
        minus = system(theta - delta, indices, False)[0]
        np.testing.assert_allclose(jac @ direction.ravel(), (plus - minus) / 2e-6, atol=1e-9)

    def test_tesseract_pair_elimination(self):
        from tesseract_density_fit import reduce_support

        x, w = reduce_support(3, 12, 21)
        self.assertLess(len(w), 12)
        self.assertTrue(np.all(np.abs(x) < 1))
        self.assertTrue(np.all(w > 0))
        np.testing.assert_allclose(w.sum(), 1.)
        self.assertLess(moment_residual("tesseract", 3, x, w * 16), 1e-12)
        self.assertLess(theoretical_weight_deviation("tesseract", x, w), 1e-13)

    def test_homogeneous_pentatope_elimination(self):
        from pentatope_density_fit import reduce_support

        bary, normalized = reduce_support(3, 15, 501)
        self.assertLess(len(bary), 15)
        self.assertTrue(np.all(bary > 0))
        self.assertTrue(np.all(normalized > 0))
        np.testing.assert_allclose(bary.sum(axis=1), 1.0, rtol=1e-14)
        x = bary[:, :4]
        w = normalized / 24
        self.assertLess(moment_residual("pentatope", 3, x, w), 1e-12)
        self.assertLess(theoretical_weight_deviation("pentatope", x, w), 1e-13)
