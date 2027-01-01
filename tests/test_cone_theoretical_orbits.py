"""Small deterministic reflected-cone density regression."""
import math
from pathlib import Path
import sys
import time
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
from cone_theoretical_orbits import fit, expand
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule
import build_atlas as atlas

class ConeDensityTest(unittest.TestCase):
    def test_degree_three_reflected_layout(self):
        # Warm, slightly rounded start on one rectangle and three x-axis pairs.
        kinds=np.array([-4,2,2,2])
        phases=np.zeros(4)
        start=np.array([[.803,.8333,1.095],[.5896,.8935,0],[.631,.995,0],[.6079,.4412,0]])
        result,error=fit(3,kinds,phases,np.random.default_rng(42),time.monotonic()+3,start)
        self.assertIsNotNone(result)
        self.assertLess(error,1e-11)
        pts,w=expand(kinds,result)
        self.assertEqual(len(w),10)
        ok,res,margin=verify('cone',3,pts,w)
        self.assertTrue(ok)
        self.assertLess(res,1e-12)
        self.assertGreater(margin,0)
        self.assertLess(atlas.theoretical_weight_deviation('cone',pts,w),1e-13)
        self.assertTrue(best_symmetric_rule(dict(domain='cone',nodes=pts.tolist(),weights=w.tolist())))

if __name__=='__main__':
    unittest.main()
