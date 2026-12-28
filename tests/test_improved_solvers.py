"""Tests for the faster Lambert, spherical, and ball specialist solvers."""
import math
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
import disk_search as ds
import disk_lambert_search as dl
import sphere_starts as ss
import sphere_grid_search as sg
import sphere_full_harmonic_search as sf
import ball_harmonic_search as bh
import ball_lambert_pair_search as bp
import ball_symmetric_search as bs

class ImprovedSolverTests(unittest.TestCase):
    def test_disk_analytic_jacobian(self):
        for k in (2,4,7):
            P=ds.Problem(13,k,(1,2,2,3))
            u=P.start()
            f,J=dl.residual_jacobian(P,u)
            np.testing.assert_allclose(f,P.residual(u),atol=2e-13,rtol=0)
            for i in [0,2,len(u)-1]:
                e=np.zeros_like(u);e[i]=1e-7
                fd=(P.residual(u+e)-P.residual(u-e))/(2e-7)
                np.testing.assert_allclose(J[:,i],fd,rtol=3e-5,atol=2e-6)
        o,_=dl.start(9,[6,14]);P,u=dl.pack(9,o);X,W=map(np.asarray,P.nodes(u))
        self.assertAlmostEqual(W.sum(),math.pi)
        warm=dl.from_rule(dict(domain='disk',nodes=X,weights=W))
        self.assertEqual(dl.orbit_count(warm),21)
        self.assertTrue(any(dl.orbit_count(v)<21 for v in dl.moves(warm)))

    def test_sphere_starters_and_derivative(self):
        for name,fn in ss.STARTS.items():
            X,geo=fn(18,42)
            self.assertEqual(len(X)*2,geo['N'])
            np.testing.assert_allclose(np.linalg.norm(X,axis=1),1,atol=1e-12)
            A=np.r_[X,-X];dist,ix=cKDTree(A).query(-A)
            self.assertLess(dist.max(),1e-12)
            self.assertTrue(np.all(ix[ix]==np.arange(len(A))))
            self.assertEqual(len(np.unique(A.round(10),axis=0)),len(A))
        X,_=ss.fibonacci_half(9)
        for fixed in [False,True]:
            s=sg.System(5,True,fixed);v=s.pack(X,np.full(len(X),2*math.pi/len(X)))
            f,J=s.residual(v,True)
            for i in [0,len(v)//2,len(v)-1]:
                e=np.zeros_like(v);e[i]=1e-7
                np.testing.assert_allclose(J[:,i],(s.residual(v+e)-s.residual(v-e))/(2e-7),rtol=3e-5,atol=2e-6)
        # Exactly fixed weights and the pole-safe derivative path.
        f,Dt,Dp=sg.real_rows(5,True,np.array([0.,math.pi]),np.array([.3,.7]),True)
        self.assertTrue(np.all(np.isfinite(Dt)) and np.all(np.isfinite(Dp)))
        self.assertEqual(len(sf.project(51,42)),65)

    def test_ball_lambert_lattice_starts(self):
        for kind in ("sc", "bcc", "fcc"):
            orbits, method = bh.lambert_grid(9, kind, 60)
            X, W = bs.expand(orbits)
            self.assertEqual(len(X), bh.count(orbits))
            self.assertEqual(len(np.unique(X, axis=0)), len(X))
            r = np.linalg.norm(X, axis=1)
            self.assertLess(r.max(), 1)
            self.assertGreater(W.min(), 0)
            self.assertAlmostEqual(W.sum(), bh.V)
            R = np.cbrt(2/np.pi*(np.arcsin(r)-r*np.sqrt(1-r*r)))
            Y = X*np.divide(R,r,out=np.ones_like(r),where=r>0)[:,None]
            np.testing.assert_allclose(bh.lambert_inverse(Y), X, atol=1e-12)
            transformed = W/np.sqrt(1-r*r)
            np.testing.assert_allclose(transformed, transformed.mean(), rtol=1e-12)
            self.assertGreaterEqual(len(bh.pack(orbits)), bh.HarmonicSystem(9).K)

    def test_ball_lambert_pair_start(self):
        X, W, method = bp.pair_start(9, "fcc", 57, 42)
        self.assertAlmostEqual(W.sum(), .5)
        self.assertGreater(W.min(), 0)
        self.assertLess(np.linalg.norm(X, axis=1).max(), 1)
        full = np.vstack([X,-X])
        self.assertEqual(len(np.unique(full,axis=0)),len(full))
        self.assertEqual(bp.atlas.rule_symmetry_key(dict(domain="ball",nodes=full,weights=np.tile(W,2))),"central")

    def test_ball_central_harmonic_derivatives(self):
        X, W, _ = bp.pair_start(9, "fcc", 57, 42)
        system = bp.CentralHarmonicSystem(8)
        f, J = system.residual_jac(X,W)
        m = len(W)
        self.assertEqual(len(f), sum((l+1)*(l+2)//2 for l in range(0,9,2)))
        v = np.r_[X.T.ravel(),W]
        for j in [0,m+2,2*m+2,3*m+5]:
            e = np.zeros_like(v)
            e[j] = 1e-7
            def values(z):
                return system.residual_jac(z[:3*m].reshape(3,-1).T,z[3*m:],False)
            np.testing.assert_allclose(J[:,j],(values(v+e)-values(v-e))/(2e-7),atol=2e-8,rtol=2e-5)

    def test_ball_harmonic_jacobian(self):
        s=bh.HarmonicSystem(9)
        orbits=[bs.Orbit('center',[],.01),bs.Orbit('axis',[.5],.05),bs.Orbit('aaa',[.3],.02),bs.Orbit('abz',[.5,.2],.01),bs.Orbit('aab',[.4,.15],.01),bs.Orbit('abc',[.6,.3,.2],.01)]
        v=bh.pack(orbits);f,J=s.residual_jacobian(orbits,v)
        for i in range(len(v)):
            e=np.zeros_like(v);e[i]=1e-6
            fd=(s.residual_jacobian(orbits,v+e)[0]-s.residual_jacobian(orbits,v-e)[0])/(2e-6)
            np.testing.assert_allclose(J[:,i],fd,rtol=3e-5,atol=3e-6)
        self.assertEqual(bh.HarmonicSystem(51).K,640)
        o,_=bh.product_start(3)
        self.assertIsNotNone(bh.validated(3,o))

if __name__=='__main__':
    unittest.main()
