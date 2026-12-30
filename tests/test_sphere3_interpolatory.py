"""Rational sphere charts certify a square unisolvent moment system."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"),str(ROOT/"code")]
from interpolatory_search import search
from verify_4d import radial_check, radial_volume_scale
from sphere3_interpolatory_proof import prove_interpolatory
import flint


class Sphere3InterpolatoryTests(unittest.TestCase):
    def test_singular_square_system_is_not_certified(self):
        # Fourteen different rational points on a great circle in S^3
        # cannot span the degree-two restricted polynomial space.
        points = [[F(1-t*t,1+t*t), F(2*t,1+t*t), F(0), F(0)]
                  for t in range(14)]
        self.assertIsNone(prove_interpolatory(2,points,[F(1,14)]*14))

    def test_certified_arb_witness(self):
        for degree in (2,3):
            with self.subTest(degree=degree):
                _,X,W = search("sphere3",degree,seed=42,tries=3,seconds=8)
                x = [[F(float(v)) for v in row] for row in X]
                w = [F(float(v)) for v in W]
                prec = flint.ctx.prec
                stored,exist = radial_check("sphere3",degree,x,w)
                self.assertEqual(flint.ctx.prec, prec)
                self.assertTrue(stored["res_ok"])
                self.assertTrue(exist["proved"],exist)
                self.assertEqual(exist["mode"],"arb-sphere3-interpolatory")
                self.assertEqual(exist["quality_proved"],"PI")
                self.assertLess(exist["dist"],1e-12)
                _,_,volume,_ = radial_volume_scale(True)
                wrong = [v/volume for v in w]
                wrong[0] += F(1,10**5)
                self.assertIsNone(prove_interpolatory(degree,x,wrong))
                self.assertIsNone(prove_interpolatory(degree,[x[0]]*len(x),wrong))
                x[0][0] += F(1,10**5)
                self.assertFalse(radial_check("sphere3",degree,x,w)[1]["proved"])


if __name__=="__main__":
    unittest.main()
