"""Regular Hopf product certifies an actual S2 rule and every S3 fiber."""
from fractions import Fraction as F
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
sys.path.insert(0,str(ROOT/'code'))
from hopf_lift import lift
from sphere3_hopf_proof import prove_hopf


class HopfProofTests(unittest.TestCase):
    def setUp(self):
        try:
            import flint
        except ImportError:
            self.skipTest("python-flint not installed")
        # Six coordinate axes form a degree-three S2 rule, with an exact
        # shared physical weight 4*pi/6. Lift to degree six on S3.
        points = np.vstack((np.eye(3),-np.eye(3)))
        base = dict(nodes=np.column_stack((points,np.full(6,4*math.pi/6))).tolist())
        x,_ = lift(base,6)
        self.x = [tuple(F(float(v)) for v in p) for p in x]
        self.w = [F(1,len(x))]*len(x)

    def test_exact_fibers_and_mismatch(self):
        result = prove_hopf(6,self.x,self.w)
        self.assertTrue(result and result['proved'],result)
        self.assertLess(float(result['dist_exact']),1e-12)
        # Duplicate a node without changing either its projected base or weight.
        bad = self.x.copy()
        bad[1] = bad[0]
        self.assertIsNone(prove_hopf(6,bad,self.w))
        # Change only a fiber weight, while preserving the total fiber mass.
        badw = self.w.copy()
        badw[0] += F(1,1000)
        badw[1] -= F(1,1000)
        self.assertIsNone(prove_hopf(6,self.x,badw))

    def test_wrong_degree(self):
        self.assertIsNone(prove_hopf(8,self.x,self.w))


if __name__ == '__main__':
    unittest.main()
