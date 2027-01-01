"""The compact recorded shell layout satisfies the current density."""
import sys
import time
import unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
from hyperball_shell_theoretical import DensitySystem, REPLAY, VOL, atlas
from atlas_symmetry import best_symmetric_rule

class HyperballDensityTest(unittest.TestCase):
    def test_degree_nine_layout(self):
        layout,z=REPLAY[9]
        system=DensitySystem(9)
        error,params=system.fit(layout,np.array(z),500,deadline=time.monotonic()+3)
        self.assertLess(error,2e-10)
        X=system.nodes(layout,params)
        self.assertEqual(len(X),224)
        r2=np.sum(X*X,axis=1)
        self.assertLess(float(r2.max()),1.)
        w=np.sqrt(1-r2);w*=VOL/w.sum()
        self.assertLess(atlas.theoretical_weight_deviation('hyperball',X,w),1e-13)
        self.assertLess(atlas.moment_residual('hyperball',9,X,w),1e-11)
        self.assertTrue(best_symmetric_rule(dict(domain='hyperball',nodes=X.tolist(),weights=w.tolist())))
