"""Numerical centre polishing retains exact D2 orbit structure and precision."""
import math
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"),str(ROOT/"tools")]
import refine_disk_d2 as refine
import build_atlas as atlas


class D2PolishTests(unittest.TestCase):
    def test_exact_dyadic_decimal_representation(self):
        for v in (0,-1,2**109+17):
            q=refine._decimal(v,110)
            self.assertEqual(Fraction(q),Fraction(v,2**110))

    def test_polish_small_perturbed_positive_rule(self):
        a,b=math.sqrt(.5)+1e-4,math.sqrt(.5)-3e-4
        w1,w2=math.pi/4+5e-5,math.pi/4-3e-5
        rule=dict(domain="disk",origin="found",quality="PI",degree=3,
                  nodes=[[a,0],[-a,0],[0,b],[0,-b]],weights=[w1,w1,w2,w2])
        points,weights,history=refine.refine(rule)
        self.assertEqual(len(points),4)
        self.assertGreater(history[0],1e-10)
        self.assertLess(history[-1],1e-24)
        self.assertGreater(min(map(Fraction,weights)),0)
        self.assertLess(atlas.moment_residual("disk",3,np.array(points,float),np.array(weights,float)),atlas.RES_TOL)
        for i,p in enumerate(points):
            self.assertTrue(any([Fraction(v) for v in q]==[-Fraction(v) for v in p]
                                and Fraction(weights[i])==Fraction(weights[j])
                                for j,q in enumerate(points)))

    def test_reject_published_rule(self):
        with self.assertRaises(ValueError):
            refine.refine(dict(domain="disk",origin="literature",quality="PI"))


if __name__=="__main__":
    unittest.main()
