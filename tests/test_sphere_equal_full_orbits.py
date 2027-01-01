"""Small full-symmetry surface orbit fit regressions."""
from pathlib import Path
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
from sphere_equal_full_orbits import data, exact_target, fit
import build_atlas as atlas

class SphereEqualFullOrbitsTests(unittest.TestCase):
    def test_invariant_derivatives(self):
        layout=(1,1,1,1,1,1)
        z=np.array([.18,.23,.31,.64])
        _,_,rows=data(layout,z)
        for j in range(len(z)):
            h=1e-6
            delta=np.eye(len(z))[j]*h
            _,_,plus=data(layout,z+delta)
            _,_,minus=data(layout,z-delta)
            for row,up,down in zip(rows,plus,minus):
                np.testing.assert_allclose((np.array(up[:2])-np.array(down[:2]))/(2*h),
                                           [row[2][j],row[3][j]],atol=2e-9)

    def test_twenty_four_point_degree_five(self):
        x,res=fit((0,0,0,0,1,0),[(1,0)],[exact_target(1,0)],24,
                  np.random.default_rng(3405),time.monotonic()+2,tries=3)
        self.assertIsNotNone(x)
        self.assertLess(res,2e-13)
        self.assertLess(atlas.moment_residual("sphere",5,x,np.full(24,4*np.pi/24)),1e-13)
if __name__=="__main__":
    unittest.main()
