"""A surface-chart inclusion can never prove a stored exterior classification."""
from fractions import Fraction as F
import itertools
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_4d
import verify_sphere
import verify_rigorous
import torus_proof
import orbit_domain_proof
from surface_proof_scope import exterior_surface_reason


class SurfaceProofScopeTests(unittest.TestCase):
    def test_degree_thresholds_and_signed_scope(self):
        for dom, degree in (("sphere", 4), ("sphere3", 4), ("torus", 8)):
            self.assertIn("impossible", exterior_surface_reason(dom, degree, "PO"))
            self.assertIn("ambient proof required", exterior_surface_reason(dom, degree-1, "PO"))
            self.assertIn("ambient proof required", exterior_surface_reason(dom, degree+5, "NO"))
            self.assertIsNone(exterior_surface_reason(dom, degree+5, "PI"))
            self.assertIsNone(exterior_surface_reason(dom, degree+5, "NI"))

    def test_hypersphere_valid_stored_residual_not_a_po_proof(self):
        # The exact 24-cell is a spherical 5-design. Perturb one of its axis
        # nodes just outside the numerical geometry tolerance, keeping the
        # full ambient stored residual well below the moment tolerance.
        x = [[F(s if j == i else 0) for j in range(4)]
             for i in range(4) for s in (-1, 1)]
        x.extend([list(v) for v in itertools.product((F(-1,2), F(1,2)), repeat=4)])
        w = [F(str(2*math.pi**2/24))]*24
        x[0][0] -= F(3,10**12)
        with patch("verify_sphere3.prove_design") as chart:
            stored, exist = verify_4d.check("sphere3", 4, x, w)
            chart.assert_not_called()
        self.assertEqual(stored["quality_exact"], "PO")
        self.assertTrue(stored["res_ok"])
        self.assertFalse(exist["proved"])
        self.assertIn("impossible", exist["reason"])
        x[0][0] += F(3,10**12)
        with patch("verify_sphere3.prove_design", return_value=dict(proved=True, dist_exact=F(0), pos=True, neg=False)) as chart:
            stored, exist = verify_4d.check("sphere3", 4, x, w)
            chart.assert_called_once()
        self.assertEqual(exist["quality_proved"], "PI")

    def test_sphere_stored_residual_and_exterior_scope(self):
        verify_sphere.bind(verify_rigorous)
        x = [[F(s if i==j else 0) for i in range(3)] for j in range(3) for s in (-1,1)]
        x[0][0] -= F(2, 10**12)
        w = [F(str(4*math.pi/6))]*6
        with patch.object(verify_sphere, "prove_sphere") as chart:
            stored, exist = verify_sphere.check(3, x, w)
            chart.assert_not_called()
        self.assertEqual(stored["quality_exact"], "PO")
        self.assertTrue(stored["res_ok"])
        self.assertFalse(exist["proved"])
        self.assertIn("ambient proof required", exist["reason"])

    def test_torus_exterior_guards_both_chart_dispatches(self):
        x = [[F(0)]*3]
        w = [F(str(8*math.pi**2))]
        with patch.object(torus_proof, "prove") as chart:
            stored, exist = torus_proof.check(1, x, w)
            chart.assert_not_called()
        self.assertEqual(stored["quality_exact"], "PO")
        self.assertTrue(stored["res_ok"])
        self.assertFalse(exist["proved"])
        self.assertIn("ambient proof required", exist["reason"])
        with patch.object(orbit_domain_proof, "prove_torus") as chart:
            stored, exist = orbit_domain_proof.check("torus", 1, x, w)
            chart.assert_not_called()
        self.assertTrue(stored["res_ok"])
        self.assertFalse(exist["proved"])
        self.assertIn("ambient proof required", exist["reason"])


if __name__ == "__main__":
    unittest.main()
