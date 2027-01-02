"""Non-antipodal weighted S³ rules require an unrestricted witness."""
from fractions import Fraction as F
from pathlib import Path
import math
import sys
import unittest

import numpy as np
from scipy.linalg import null_space

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from sphere3_free_proof import prove_free
from verify_4d import radial_check, radial_volume_scale


class FreeSphereProofTests(unittest.TestCase):
    def setUp(self):
        try:
            import flint
        except ImportError:
            self.skipTest("python-flint not installed")
        # A union of two differently oriented regular 4-simplexes, with
        # different total masses, integrates the degree-2 moments.
        X = math.sqrt(5/4)*null_space(np.ones((1,5)))
        a,b = 3/5,4/5
        R = np.array([[a,b,0,0],[-b,a,0,0],[0,0,b,-a],[0,0,a,b]])
        X = np.vstack((X,X@R))
        self.X = [tuple(F(float(v)) for v in x) for x in X]
        self.W = [F(1,15)]*5+[F(2,15)]*5

    def test_unrestricted_rule(self):
        proof = prove_free(2,self.X,self.W)
        self.assertTrue(proof["proved"],proof)
        self.assertTrue(proof["pos"])
        self.assertLess(proof["dist"],1e-10)
        self.assertEqual(proof["equations"],14)
        stored,proof = radial_check("sphere3",2,self.X,
                                   [w*radial_volume_scale(True)[2] for w in self.W])
        self.assertTrue(stored["res_ok"])
        self.assertTrue(proof["proved"],proof)
        self.assertEqual(proof["mode"],"free-weighted-sphere3-krawczyk")

    def test_wrong_degree(self):
        stored,proof = radial_check("sphere3",3,self.X,
                                   [w*radial_volume_scale(True)[2] for w in self.W])
        self.assertFalse(stored["res_ok"])
        self.assertFalse(proof["proved"])

    def test_fixed_equal_uses_own_witness(self):
        proof = prove_free(2,self.X,[F(1,10)]*10)
        self.assertFalse(proof["proved"])
        self.assertIn("fixed equal",proof["reason"])


if __name__=="__main__":
    unittest.main()
