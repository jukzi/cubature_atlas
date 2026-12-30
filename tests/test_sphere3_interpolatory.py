"""Rational sphere charts certify a square unisolvent moment system."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"),str(ROOT/"code")]
from interpolatory_search import search
from verify_4d import radial_check


class Sphere3InterpolatoryTests(unittest.TestCase):
    def test_exact_rational_witness(self):
        for degree in (2,3):
            with self.subTest(degree=degree):
                _,X,W = search("sphere3",degree,seed=42,tries=3,seconds=8)
                x = [[F(float(v)) for v in row] for row in X]
                w = [F(float(v)) for v in W]
                stored,exist = radial_check("sphere3",degree,x,w)
                self.assertTrue(stored["res_ok"])
                self.assertTrue(exist["proved"],exist)
                self.assertEqual(exist["mode"],"exact-sphere3-interpolatory")
                self.assertEqual(exist["quality_proved"],"PI")
                self.assertLess(exist["dist"],1e-12)
                x[0][0] += F(1,10**5)
                self.assertFalse(radial_check("sphere3",degree,x,w)[1]["proved"])


if __name__=="__main__":
    unittest.main()
