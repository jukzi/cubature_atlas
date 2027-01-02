"""Exact full O_h proof branch and negative regressions."""
from fractions import Fraction
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "tools"))
from sphere_octahedral_proof import basis, images, moment, prove


class OctahedralProofTests(unittest.TestCase):
    def setUp(self):
        q = Fraction("0.57735026918962576450914878050195746")
        axes = sorted(images((Fraction(0), Fraction(0), Fraction(1))))
        cube = sorted(images((q, q, q)))
        self.X = axes + cube
        self.W = [Fraction("0.8377580409572781969233715688745341")]*6
        self.W += [Fraction("0.9424777960769379715387930149838509")]*8

    def test_exact_basis_dimensions_and_moments(self):
        self.assertEqual(len(basis(125)), 352)
        self.assertEqual(len(basis(131)), 385)
        self.assertEqual(moment(0,0), 1)
        self.assertEqual(moment(1,0), Fraction(3,5))
        self.assertEqual(moment(0,1), Fraction(9,35))

    def test_degree5_source_and_stored_residual(self):
        proof = prove(5, self.X, self.W)
        self.assertIsNotNone(proof)
        self.assertTrue(proof["proved"])
        self.assertEqual(proof["quality_proved"], "PI")
        self.assertEqual(proof["equations"], 2)
        self.assertLess(proof["dist"], 1e-30)
        self.assertLess(proof["res_bound"], 1e-28)

    def test_variable_chart_degree9_and_bad_coordinate(self):
        # Published 38-node Lebedev rule, rounded decimal center.
        q = Fraction("0.5773502691896257")
        key = (Fraction(0), Fraction("0.4597008433809831"),
               Fraction("0.8880738339771153"))
        X = sorted(images((Fraction(0), Fraction(0), Fraction(1))))
        X += sorted(images((q, q, q)))
        X += sorted(images(key))
        W = [Fraction("0.11967972013675403")]*6
        W += [Fraction("0.4039190554615448")]*8
        W += [Fraction("0.35903916041026207")]*24
        out = prove(9, X, W)
        self.assertIsNotNone(out)
        self.assertEqual(out["equations"], 4)
        self.assertLess(out["res_bound"], 1e-12)
        # Exact full symmetry alone does not certify a wrong orbit position.
        X[-24:] = sorted(images((Fraction(0), Fraction("0.46"), key[-1])))
        self.assertIsNone(prove(9, X, W))

    def test_reject_wrong_degree(self):
        self.assertIsNone(prove(6, self.X, self.W))

    def test_reject_missing_duplicate_or_unequal_orbit_weight(self):
        self.assertIsNone(prove(5, self.X[:-1], self.W[:-1]))
        self.assertIsNone(prove(5, self.X[:-1]+self.X[:1], self.W))
        self.assertIsNone(prove(5, self.X, [self.W[0]*2]+self.W[1:]))

    def test_reject_far_and_signed(self):
        self.assertIsNone(prove(5, self.X, [w*2 for w in self.W]))
        self.assertIsNone(prove(5, self.X, [-w for w in self.W]))


if __name__ == "__main__":
    unittest.main()
