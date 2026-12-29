import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))

import numpy as np

import atlas_symmetry
import build_atlas
import torus_proof


def product_rule(n):
    """Equally spaced angle around the axis, equally spaced angles around the tube with the weight R + cos v."""
    K, m = n + 1, n + 2
    X, W = [], []
    for i in range(K):
        u = 2 * np.pi * i / K
        for j in range(m):
            v = 2 * np.pi * (j + 0.5) / m
            r = 2 + np.cos(v)
            X.append([r * np.cos(u), r * np.sin(u), np.sin(v)])
            W.append(r * (2 * np.pi / K) * (2 * np.pi / m))
    return X, W


class TorusTest(unittest.TestCase):
    def test_area_and_moments(self):
        exps, vals = build_atlas.monomials("torus", 4)
        val = {tuple(int(c) for c in e): v for e, v in zip(exps, vals)}
        self.assertAlmostEqual(val[(0, 0, 0)], 8 * np.pi ** 2)
        # z^2 = sin^2 v: area / 2; x^2 + y^2 = (R + cos v)^2: 2 pi * (2 pi R^3 + 3 pi R) = 44 pi^2
        self.assertAlmostEqual(val[(0, 0, 2)], 4 * np.pi ** 2)
        self.assertAlmostEqual(2 * val[(2, 0, 0)], 44 * np.pi ** 2)

    def test_margin(self):
        self.assertAlmostEqual(build_atlas.margin("torus", np.array([[3.0, 0.0, 0.0]])), 0.0)
        self.assertLess(build_atlas.margin("torus", np.array([[2.0, 0.0, 0.0]])), -0.9)

    def test_symmetry_of_product_rule(self):
        X, W = product_rule(3)
        rule = dict(domain="torus", nodes=np.array(X), weights=np.array(W))
        # 4 rotations times the mirror z -> -z times the vertical mirrors
        self.assertEqual(atlas_symmetry.rule_symmetry_key(rule), "g16")

    def test_product_rules_are_proved(self):
        for n in (3, 7):
            X, W = product_rule(n)
            Xq = [[Fraction(float(c)) for c in p] for p in X]
            Wq = [Fraction(float(w)) for w in W]
            stored, exist = torus_proof.check(n, Xq, Wq)
            self.assertTrue(exist["proved"], exist)
            self.assertTrue(stored["res_ok"], stored)
            Xq[0][2] += Fraction(1, 10 ** 6)
            self.assertFalse(torus_proof.check(n, Xq, Wq)[1]["proved"])

    def test_symmetric_rules_with_negative_weights_are_proved_in_the_orbit_space(self):
        import import_torus_fedotova
        for n in (5, 7, 11):
            X, W, _ = import_torus_fedotova.solve(n)
            Xq = [[Fraction(float(c)) for c in p] for p in X]
            Wq = [Fraction(float(w)) for w in W]
            stored, exist = torus_proof.check(n, Xq, Wq)
            self.assertTrue(exist["proved"], exist)
            self.assertTrue(exist["neg"] and not exist["pos"], exist)
            self.assertTrue(stored["res_ok"], stored)
        # a perturbed node breaks the symmetry: no proof
        Xq[0][2] += Fraction(1, 10 ** 6)
        self.assertFalse(torus_proof.check(n, Xq, Wq)[1]["proved"])


if __name__ == "__main__":
    unittest.main()
