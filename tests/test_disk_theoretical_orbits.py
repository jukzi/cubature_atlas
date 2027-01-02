"""Prescribed disk D2 orbit density and analytic derivative regressions."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
from disk_theoretical_orbits import model, expand, atlas, best_symmetric_rule
from family_search import symmetric_fixed_solver_available


class DiskTheoreticalOrbitTests(unittest.TestCase):
    def test_jacobian_with_density_normalization(self):
        for layout,z in [
            ((0,1,1,2), np.array([.81,.68,.37,.22,.71,1.15])),
            ((1,1,0,2), np.array([.52,.42,.69,.34,1.22])),
            ((1,1,2,0), np.array([.22,.33,.41])),
        ]:
            fun=model(7,layout)
            h=1e-6
            numerical=np.column_stack([(fun(z+h*v)-fun(z-h*v))/(2*h) for v in np.eye(len(z))])
            np.testing.assert_allclose(fun(z,True),numerical,atol=2e-8,rtol=2e-8)

    def test_q5_full_moment_and_density(self):
        layout=(0,0,1,2)
        fun=model(5,layout)
        sol=least_squares(fun,[.6,.8,.42,.4,1.1],
                         jac=lambda z:fun(z,True),
                         bounds=([1e-5]*5,[1-1e-6]*3+[math.pi/2-1e-5]*2),
                         x_scale="jac",gtol=1e-13,ftol=1e-13,xtol=1e-13)
        self.assertLess(max(abs(sol.fun)),1e-12)
        p,w=expand(layout,sol.x)
        self.assertEqual(len(p),10)
        self.assertLess(atlas.moment_residual("disk",5,p,w),atlas.RES_TOL)
        self.assertLess(atlas.theoretical_weight_deviation("disk",p,w),atlas.THEO_WEIGHT_TOL)
        self.assertTrue(best_symmetric_rule(dict(domain="disk",nodes=p,weights=w)))
        self.assertTrue(symmetric_fixed_solver_available("symmetric_theoretical_weights","disk",5))


if __name__=="__main__":
    unittest.main()
