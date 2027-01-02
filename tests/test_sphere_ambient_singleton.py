"""Outside degree-one sphere singleton proofs use actual ambient coordinates."""
from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_sphere
import verify_4d
import verify_rigorous


class SphereAmbientSingletonTests(unittest.TestCase):
    def rule(self, dim):
        # Same scale of decimal rounding as an independently stored PO fit.
        area = 4*math.pi if dim == 3 else 2*math.pi**2
        return [[Fraction(1, 10**16)]*dim], [Fraction(str(area))]

    def check(self, dim, degree, x, w):
        if dim == 3:
            verify_sphere.bind(verify_rigorous)
            return verify_sphere.check(degree, x, w)
        return verify_4d.check("sphere3", degree, x, w)

    def test_exact_centroid_witness_both_spheres(self):
        for dim in (3, 4):
            with self.subTest(dim=dim):
                x, w = self.rule(dim)
                stored, exist = self.check(dim, 1, x, w)
                self.assertEqual(stored["quality_exact"], "PO")
                self.assertTrue(stored["res_ok"])
                self.assertTrue(exist["proved"])
                self.assertEqual(exist["quality_proved"], "PO")
                self.assertTrue(exist["outside"])
                self.assertLess(exist["dist"], 1e-12)
                self.assertEqual(exist["witness"]["nodes"], [[0]*dim])
                self.assertGreaterEqual(stored["res_bound"], float(abs(w[0]*x[0][0]/w[0])))

    def test_wrong_ambient_linear_moment_and_mass_are_rejected(self):
        for dim in (3, 4):
            with self.subTest(dim=dim):
                x, w = self.rule(dim)
                x[0][0] = Fraction(1, 10**6)
                stored, exist = self.check(dim, 1, x, w)
                self.assertFalse(stored["res_ok"])
                self.assertFalse(exist["proved"])
                x, w = self.rule(dim)
                w[0] += Fraction(1, 10**6)
                stored, exist = self.check(dim, 1, x, w)
                self.assertFalse(stored["res_ok"])
                self.assertFalse(exist["proved"])

    def test_distance_guard_not_only_residual(self):
        for dim in (3, 4):
            x, w = self.rule(dim)
            w[0] += Fraction(2, 10**12)
            stored, exist = self.check(dim, 1, x, w)
            self.assertTrue(stored["res_ok"])
            self.assertFalse(exist["proved"])

    def test_degree_two_routes_do_not_use_centroid_witness(self):
        x, w = self.rule(3)
        with patch.object(verify_sphere, "prove_sphere", return_value={"proved":False, "reason":"degree two"}) as proof:
            stored, exist = self.check(3, 2, x, w)
            proof.assert_not_called()
            self.assertFalse(exist["proved"])
            self.assertIn("ambient proof required", exist["reason"])
        x, w = self.rule(4)
        with patch.object(verify_4d, "radial_check", return_value=({}, {"proved":False})) as proof:
            _, exist = self.check(4, 2, x, w)
            proof.assert_called_once()
            self.assertFalse(exist["proved"])
