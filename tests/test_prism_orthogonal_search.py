"""Numerical basis and orbit reconstruction regression checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
from prism_orthogonal_search import System, expand, orbits, triangle_degree

class PrismOrthogonalTests(unittest.TestCase):
    def test_invariant_rank_and_derivative(self):
        for n,k in [(21,214),(25,335)]:
            s=System(n)
            self.assertEqual(s.K,k)
            B=np.array([[.2,.3,.5],[.13,.37,.5]])
            z=np.array([.31,.73])
            F,G,H=s.evaluate(B,z)
            h=1e-6
            b=B.copy()
            b[0,0]+=h
            b[0,1]-=h
            plus=s.evaluate(b,z)[0][:,0]
            b[0,0]-=2*h
            b[0,1]+=2*h
            minus=s.evaluate(b,z)[0][:,0]
            np.testing.assert_allclose((plus-minus)/(2*h),G[:,0,0]-G[:,0,1],atol=2e-6,rtol=2e-5)
            v=z.copy()
            v[0]+=h
            plus=s.evaluate(B,v)[0][:,0]
            v[0]-=2*h
            minus=s.evaluate(B,v)[0][:,0]
            np.testing.assert_allclose((plus-minus)/(2*h),H[:,0],atol=2e-6,rtol=2e-5)
            np.testing.assert_allclose(F,s.evaluate(B[:,[2,0,1]],-z)[0],atol=1e-11)

    def test_orbit_reconstruction(self):
        rows=np.array([[1/3,1/3,1/3,0.,.1],[.2,.2,.6,.4,.3],[.1,.3,.6,.8,.6]])
        X,W=expand(rows)
        A,B=expand(orbits(X,W))
        self.assertEqual(len(X),19)
        self.assertEqual(len(A),len(X))
        self.assertAlmostEqual(B.sum(),1.)
        np.testing.assert_allclose(sorted(W),sorted(B))
