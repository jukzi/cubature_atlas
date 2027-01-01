"""Small deterministic checks for warm reflected-ring layout construction."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'code'),str(ROOT/'tools')]
from cylinder_equal_warm import replicate_layout


class CylinderEqualWarmTest(unittest.TestCase):
    def test_replication_preserves_high_order_and_avoids_midplane_copies(self):
        points = np.array([[.4,0.],[.6,.5],[0.,.9]])
        orders = np.array([8,14,1])
        mid = np.array([True,False,False])
        phase = np.array([0.,np.pi/14,0.])
        X,O,H,A = replicate_layout((points,orders,mid,phase),8,16,130,1,np.random.default_rng(42))
        self.assertGreater(len(X),len(points))
        self.assertEqual(O[1],16)
        self.assertFalse(H[len(points):].any())
        self.assertTrue((X[len(points):,1]>0).all())
        self.assertTrue((O[len(points):]>1).all())
        self.assertLess(int(np.sum(O*np.where(H,1,2))),130)


if __name__ == '__main__':
    unittest.main()
