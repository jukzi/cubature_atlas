"""Exact rational witnesses for overdetermined low-degree literature rules."""
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_rigorous as vr


class RationalWitness(unittest.TestCase):
    def test_cube_axes(self):
        points = [tuple(F(s if i == j else 0) for i in range(3))
                  for j in range(3) for s in (-1, 1)]
        weights = [F("1.3333333333333333333333333333333333333")]*6
        stored = vr.stored_check("cube", 3, points, weights)
        exact = vr.rational_witness("cube", 3, points, weights)
        self.assertIsNotNone(exact)
        vr.set_quality_proved(exact, stored)
        self.assertEqual(vr.verdict(dict(stored=stored, exist=exact, quality="PI")), (True, True))
        self.assertLess(exact["dist"], 1e-36)
        self.assertIsNone(vr.rational_witness("cube", 4, points, weights))

    def test_triangle_edge_midpoints(self):
        points = [(F(1,2),F(1,2)),(F(1,2),F(0)),(F(0),F(1,2))]
        weights = [F("0.166666666666666657414808128123695")]*3
        stored = vr.stored_check("triangle", 2, points, weights)
        exact = vr.rational_witness("triangle", 2, points, weights)
        self.assertIsNotNone(exact)
        vr.set_quality_proved(exact, stored)
        self.assertEqual(vr.verdict(dict(stored=stored, exist=exact, quality="PI")), (True, True))
        self.assertLess(exact["dist"], 1e-16)
        self.assertIsNone(vr.rational_witness("triangle", 3, points, weights))
        self.assertIsNone(vr.rational_witness("triangle", 2, points, [F(1,6)+F(1,10**9)]*3))
        self.assertIsNone(vr.rational_witness("triangle", 13, points, weights))
        self.assertIsNone(vr.rational_witness("triangle", 2, [points[0]]*3, weights))
