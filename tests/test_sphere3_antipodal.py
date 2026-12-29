"""Rigorous S^3 existence checks for antipodal, non-template rules."""
from fractions import Fraction as F
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from verify_4d import radial_volume_scale, radial_check
from sphere3_antipodal_proof import prove_antipodal, reflection_setup, prove_orbits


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

    def test_reflection_restricted_polynomials(self):
        nodes=rotated_crosspolytope()
        weights=[F(1,8)]*8
        setup=reflection_setup(3,nodes,weights,2)
        self.assertIsNotNone(setup)
        result=prove_orbits(*setup,nodes,weights,"mirror-test")
        self.assertTrue(result["proved"],result)


if __name__=="__main__":
    unittest.main()
