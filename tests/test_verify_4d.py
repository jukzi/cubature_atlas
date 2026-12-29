"""Interval proof of fully symmetric rules on the tesseract and the pentatope (tools/verify_4d.py)."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_4d

A3 = Fraction("0.577350269189625764509148780502")        # 1 / sqrt(3)


def tesseract_rule(a):
    nodes = [tuple(s * a for s in signs) for signs in product((1, -1), repeat=4)]
    return nodes, [Fraction(1)] * 16


class Verify4dTests(unittest.TestCase):
    def test_central_basis_all_invariants(self):
        basis = verify_4d.CentralBasis(5)
        self.assertEqual(len(basis.exps), 46)
        self.assertIn((1, 1, 0, 0), basis.exps)
        self.assertEqual(basis.integrals[basis.exps.index((1, 1, 0, 0))], 0)
        self.assertNotIn((1, 0, 0, 0), basis.exps)

    def test_central_rule_degree_three(self):
        # Rotated cross-polytope has covariance I/3 and is exact to degree 3.
        # Rotate coordinates 0,1 by arctan(3/4), breaking full and quarter-turn symmetry.
        a = Fraction("1.154700538379251529")
        # Orthogonal 4D Hadamard matrix first spreads cross-polytope axes
        # through all coordinates; a 3/5,4/5 rotation preserves interiority.
        cols = [(1,1,1,1),(1,-1,1,-1),(1,1,-1,-1),(1,-1,-1,1)]
        nodes = []
        for x,y,z,t in cols:
            v = (a*(3*x-4*y)/10,a*(4*x+3*y)/10,a*z/2,a*t/2)
            v = ((24*v[0]-7*v[2])/25,v[1],(7*v[0]+24*v[2])/25,v[3])
            nodes += [v,tuple(-u for u in v)]
        weights = [Fraction(2)]*8
        self.assertIsNotNone(verify_4d.central_orbits(nodes, weights))
        stored, exist = verify_4d.check("tesseract",3,nodes,weights)
        self.assertTrue(exist["proved"],exist)
        self.assertTrue(stored["res_ok"])
        self.assertEqual(exist["equations"],11)
        weights[0] += Fraction(1,100)
        self.assertIsNone(verify_4d.central_orbits(nodes, weights))

    def test_central_origin_and_missing_pair(self):
        z = (Fraction(0),)*4
        a = (Fraction(1,3),Fraction(1,5),Fraction(2,7),Fraction(1,2))
        nodes = [z,a,tuple(-x for x in a)]
        self.assertEqual(len(verify_4d.central_orbits(nodes,[Fraction(1)]*3)),2)
        self.assertIsNone(verify_4d.central_orbits(nodes[:-1],[Fraction(1)]*2))
        self.assertIsNone(verify_4d.central_orbits([z,z]+nodes[1:], [Fraction(1)]*4))

    def test_quarter_turn_degree_three(self):
        # Two independent rotated squares have coordinate variance 1/3.
        a = Fraction("0.81649658092772603273")
        z = Fraction(0)
        nodes = [(x, y, z, z) for x, y in product((a, -a), repeat=2)]
        nodes += [(z, z, x, y) for x, y in product((a, -a), repeat=2)]
        weights = [Fraction(2)] * 8
        stored, exist = verify_4d.check("tesseract", 3, nodes, weights)
        self.assertTrue(exist["proved"], exist)
        self.assertTrue(stored["res_ok"])
        self.assertEqual(exist["equations"], 5)
        weights[0] += Fraction(1, 100)
        self.assertIsNone(verify_4d.quarter_turn_orbits(nodes, weights))
        self.assertIsNone(verify_4d.quarter_turn_orbits(nodes[:-1], weights[1:]))

    def test_quarter_turn_degree_seven(self):
        basis = verify_4d.QuarterTurnBasis(7)
        self.assertEqual(len(basis.exps), 64)
        self.assertNotIn((1, 1, 0, 0), basis.exps)
        self.assertIn((1, 1, 1, 1), basis.exps)
        self.assertEqual(basis.integrals[basis.exps.index((1, 1, 1, 1))], 0)

    def test_tesseract_degree_three_is_proved(self):
        nodes, weights = tesseract_rule(A3)
        stored, exist = verify_4d.check("tesseract", 3, nodes, weights)
        self.assertTrue(exist["proved"], exist)
        self.assertTrue(exist["pos"])
        self.assertTrue(stored["res_ok"])
        self.assertLess(exist["dist"], 1e-15)
        self.assertEqual(stored["quality_exact"], "PI")

    def test_wrong_rule_is_far_from_the_proven_rule(self):
        # an exact rule exists near the wrong numbers, but the stored numbers are far from it and do not satisfy the equations
        nodes, weights = tesseract_rule(Fraction(6, 10))
        stored, exist = verify_4d.check("tesseract", 3, nodes, weights)
        self.assertFalse(stored["res_ok"])
        self.assertGreater(stored["res_bound"], 1e-3)

    def test_pentatope_degree_two_is_proved(self):
        a = Fraction("0.118350341907227396726757197509")   # the orbit (b, b, b, b, 1 - 4 b) of the five-point rule of degree 2
        # lambda = (a, a, a, a, 1 - 4 a) has the first four coordinates a: nodes x = (a, a, a, a) and the three images
        b = 1 - 4 * a
        nodes = []
        for k in range(5):
            lam = [a] * 5
            lam[k] = b
            nodes.append(tuple(lam[:4]))
        stored, exist = verify_4d.check("pentatope", 2, nodes, [Fraction(1, 120)] * 5)
        self.assertTrue(exist["proved"], exist)
        self.assertTrue(stored["res_ok"])

    def test_rule_without_full_symmetry_is_reported(self):
        nodes, weights = tesseract_rule(A3)
        nodes[0] = tuple(v * Fraction(99, 100) for v in nodes[0])
        stored, exist = verify_4d.check("tesseract", 3, nodes, weights)
        self.assertFalse(exist["proved"])


if __name__ == "__main__":
    unittest.main()
