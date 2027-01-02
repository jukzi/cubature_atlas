"""Analytic Cartesian exterior torus cubatures, with no rule-data fixtures."""
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import torus_ambient_proof as proof


def axes(signed=False):
    """Degree-three axis pairs, optionally with a negative centroid weight."""
    area = 8 * math.pi**2
    weight = area / (3 if signed else 6)
    coords = []
    weights = []
    for axis in range(3):
        exponents = [0, 0, 0]
        exponents[axis] = 2
        moment = float(proof.moment_over_pi2(*exponents)) * math.pi**2
        radius = math.sqrt(moment / (2 * weight))
        for sign in (-1, 1):
            point = [Fraction(0)] * 3
            point[axis] = Fraction(str(sign * radius))
            coords.append(point)
            weights.append(Fraction(str(weight)))
    if signed:
        coords.append([Fraction(0)] * 3)
        weights.append(Fraction(str(-area)))
    return coords, weights


class TorusAmbientProofTests(unittest.TestCase):
    def test_exact_positive_and_signed_exterior_witnesses(self):
        for signed in (False, True):
            with self.subTest(signed=signed):
                X, W = axes(signed)
                self.assertTrue(proof.exterior_stored(X))
                stored, exist = proof.check(3, X, W)
                self.assertTrue(stored["res_ok"], stored)
                self.assertTrue(exist["proved"], exist)
                self.assertTrue(exist["outside"])
                self.assertEqual(exist["quality_proved"], "NO" if signed else "PO")
                self.assertLess(exist["dist"], 1e-10)

    def test_surface_points_not_dispatched(self):
        self.assertFalse(proof.exterior_stored([(3, 0, 0), (1, 0, 0), (2, 0, 1)]))

    def test_full_ambient_equations_cannot_drop_quartic(self):
        identity = [(np.eye(3, dtype=int), np.arange(6))]
        self.assertEqual(len(proof._equations(7, identity)), 120)
        X, W = axes()
        self.assertFalse(proof.check(4, X, W)[0]["res_ok"])
        self.assertFalse(proof._prove(8, X, W, identity)["proved"])

    def test_axis_interval_does_not_make_distance_nan(self):
        from flint import arb
        self.assertGreater(proof._surface_distance([arb(0, 1e-12)] * 3).lower(), 0.9)


if __name__ == "__main__":
    unittest.main()
