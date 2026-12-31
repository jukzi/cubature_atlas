"""Rigorous S^3 existence checks for antipodal, non-template rules."""
from fractions import Fraction as F
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from verify_4d import radial_volume_scale, radial_check
from sphere3_antipodal_proof import prove_antipodal, reflection_setup, prove_orbits, prove_equal_free


def rotated_crosspolytope():
    # An orthogonal rational 4-D matrix: rotate in a coordinate plane.
    a=F(3,5);b=F(4,5)
    reps=[(a,b,F(0),F(0)),(-b,a,F(0),F(0)),(F(0),F(0),F(1),F(0)),(F(0),F(0),F(0),F(1))]
    return reps+[tuple(-v for v in x) for x in reps]


class AntipodalProofTests(unittest.TestCase):
    def setUp(self):
        try: import flint
        except ImportError:self.skipTest("python-flint not installed")

    def test_rotated_crosspolytope(self):
        nodes=rotated_crosspolytope()
        # Perturb one antipodal pair and keep the original stored decimals.
        nodes[0]=tuple(x+F(1,10**13) for x in nodes[0])
        nodes[4]=tuple(-x for x in nodes[0])
        weights=[radial_volume_scale(True)[2]/8]*8
        stored,proof=radial_check("sphere3",3,nodes,weights)
        self.assertTrue(stored["res_ok"])
        self.assertTrue(proof["proved"],proof)
        self.assertEqual(proof["mode"],"antipodal-sphere3-krawczyk")
        self.assertEqual(proof["quality_proved"],"PI")
        self.assertGreater(proof["dist"],0)
        self.assertLess(proof["dist"],1e-8)

    def test_not_antipodal(self):
        nodes=rotated_crosspolytope()
        nodes[0]=(F(1),F(0),F(0),F(0))
        result=prove_antipodal(3,nodes,[F(1,8)]*8)
        self.assertFalse(result["proved"])
        self.assertIn("antipodal",result["reason"])

    def test_nonexact_degree_is_not_certified(self):
        nodes=rotated_crosspolytope()
        self.assertFalse(prove_antipodal(5,nodes,[F(1,8)]*8)["proved"])

    def test_unrestricted_equal_weight_design(self):
        import numpy as np
        # Union of two equal-weight degree-two designs: a crosspolytope
        # and a regular simplex. Rotate the simplex and perturb one
        # coordinate so neither a template nor exact antipodes apply.
        basis = np.linalg.qr(np.eye(5)[:, :4] - 0.2)[0]
        rot = np.linalg.qr(np.random.default_rng(42).normal(size=(4,4)))[0]
        simplex = np.sqrt(5/4) * basis @ rot
        points = list(rotated_crosspolytope()) + [tuple(F(float(v)) for v in x)
                                                 for x in simplex]
        points[-1] = tuple(x+F(1,10**14) for x in points[-1])
        W = [F(1,len(points))]*len(points)
        result = prove_equal_free(2,points,W)
        self.assertTrue(result["proved"],result)
        self.assertTrue(result["pos"])
        self.assertLess(result["dist"],1e-10)
        volume = radial_volume_scale(True)[2]
        stored, proof = radial_check("sphere3",2,points,[w*volume for w in W])
        self.assertTrue(stored["res_ok"])
        self.assertEqual(proof["mode"],"equal-free-sphere3-krawczyk")
        self.assertFalse(prove_equal_free(3,points,W)["proved"])
        wrong = W.copy()
        wrong[0] += F(1,1000)
        self.assertFalse(prove_equal_free(2,points,wrong)["proved"])

    def test_reflection_restricted_polynomials(self):
        nodes=rotated_crosspolytope()
        weights=[F(1,8)]*8
        setup=reflection_setup(3,nodes,weights,2)
        self.assertIsNotNone(setup)
        result=prove_orbits(*setup,nodes,weights,"mirror-test")
        self.assertTrue(result["proved"],result)


if __name__=="__main__":
    unittest.main()
