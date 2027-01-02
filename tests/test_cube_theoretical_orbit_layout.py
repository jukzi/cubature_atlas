"""Tests for the full-octahedral theoretical-weight orbit layout search."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from cube_theoretical_orbit_layout import System, layouts


class CubeLayoutTest(unittest.TestCase):
    def test_strata(self):
        for i,n in enumerate((1,6,12,8,24,24,48)):
            if i==0:
                continue
            layout=tuple(int(j==i) for j in range(7))
            s=System(5,layout)
            X,W=s.expand(np.linspace(.5,1.1,s.nvar))
            self.assertEqual(len(X),n)
            self.assertAlmostEqual(sum(W),8)
            self.assertTrue(np.all(np.abs(X)<1))
            self.assertGreater(min(W),0)

    def test_analytic_jacobian(self):
        s=System(9,(1,1,1,1,1,1,1))
        t=np.linspace(.3,1.4,s.nvar)
        r,J=s.resjac(t)
        h=1e-6
        numerical=np.column_stack([(s.resjac(t+e*h)[0]-s.resjac(t-e*h)[0])/(2*h)
                                   for e in np.eye(s.nvar)])
        np.testing.assert_allclose(J,numerical,rtol=1e-6,atol=2e-10)

    def test_count_bound(self):
        result=list(layouts(32,3))
        self.assertIn((0,2,0,1,0,0,0),result)
        self.assertTrue(all(sum(a*b for a,b in zip(l,(1,6,12,8,24,24,48)))<=32 for l in result))
