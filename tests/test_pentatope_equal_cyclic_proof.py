import math
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from pentatope_equal_cyclic_proof import invariant_count, orbit_centres, prove_equal_cyclic
import verify_4d


class PentatopeEqualCyclicTests(unittest.TestCase):
    def setUp(self):
        # A regular simplex of five equal-weight nodes, degree two.
        a = Fraction((1+4/math.sqrt(6))/5)
        b = (1-a)/4
        bary = (a,b,b,b,b)
        self.x = [(bary[i:]+bary[:i])[:4] for i in [3,0,4,1,2]]
        self.w = [Fraction(1,120)]*5

    def test_invariant_dimensions_match_homogeneous_orbits(self):
        for d in (1,2,5,10,11,12):
            self.assertEqual(invariant_count(d)+1,len(verify_4d.CyclicSimplexBasis(d).exps))

    def test_complete_rule_fixed_equal_proof(self):
        stored,proof = verify_4d.check("pentatope",2,self.x,self.w)
        self.assertTrue(stored["res_ok"])
        self.assertTrue(proof["proved"])
        self.assertEqual(proof["mode"],"fixed-equal-weight-c5-orthogonal-krawczyk")
        self.assertEqual(proof["exact_weight"],"1/120")
        self.assertEqual(proof["quality_proved"],"PI")
        self.assertEqual(proof["equations"],2)
        self.assertLess(proof["dist"],1e-12)

    def test_exact_centroid_plus_cycle(self):
        # Six equal masses: one centre and a regular five-node orbit.
        # Solving the degree-two second moment gives s²=1/5.
        a = Fraction((1+4/math.sqrt(5))/5)
        b = (1-a)/4
        bary = (a,b,b,b,b)
        X = [(bary[i:]+bary[:i])[:4] for i in [3,0,4,1,2]]
        X.insert(2, (Fraction(1,5),)*4)
        W = [Fraction(1,144)]*6
        stored, proof = verify_4d.check("pentatope",2,X,W)
        self.assertTrue(stored["res_ok"])
        self.assertTrue(proof["proved"],proof)
        self.assertTrue(proof["fixed_centroid"])
        self.assertEqual(proof["exact_weight"],"1/144")
        self.assertEqual(proof["mode"],"fixed-equal-weight-c5-orthogonal-krawczyk")
        # No centroid or two centroid copies cannot masquerade as a
        # six-node C5 rule, even though its count has the right remainder.
        X[2] = (Fraction(1,6),)*4
        self.assertIsNone(prove_equal_cyclic(2,X,W))
        X[2] = (Fraction(1,5),)*4
        X[3] = X[2]
        self.assertIsNone(prove_equal_cyclic(2,X,W))

    def test_missing_and_non_equal_nodes_rejected(self):
        points = list(self.x)
        points[-1] = points[0]
        self.assertIsNone(orbit_centres(points))
        self.assertIsNone(prove_equal_cyclic(2,points,self.w))
        weights = list(self.w)
        weights[-1] += Fraction(1,10000)
        self.assertIsNone(prove_equal_cyclic(2,self.x,weights))
        # A symmetric centre repeated as five points is not a five-cycle.
        self.assertIsNone(orbit_centres([(Fraction(1,5),)*4]*5))


if __name__ == "__main__":
    unittest.main()
