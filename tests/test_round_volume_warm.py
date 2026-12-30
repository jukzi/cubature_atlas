"""Small regressions for analytic warm cylinder/cone moment fitting."""
from pathlib import Path
import sys
import unittest
import time

import numpy as np
from scipy.optimize._numdiff import approx_derivative

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from round_volume_warm import System, PolarSystem, ConePolar, modes, merge, transforms, compress, expand, fade_fit
from cone_degree_extend import split

class RoundVolumeWarmTests(unittest.TestCase):
    def test_derivative_with_margin(self):
        for domain in ("cylinder","cone"):
            X=np.array([[.2,.3,.5],[-.2,.1,.7],[.0,.0,.3]])
            W=np.array([.3,.4,.3])
            S=System(domain,5,X,W,np.ones(3,int),"none",1e-4)
            p=S.p[S.mask]
            _,J=S.evaluate(p,True)
            Jn=approx_derivative(lambda t:S.evaluate(t,False)[0],p)
            np.testing.assert_allclose(J,Jn,rtol=1e-6,atol=5e-8)

    def test_invariant_dimensions(self):
        self.assertEqual(len(modes(6,"none")),84)
        self.assertEqual(len(modes(8,"none")),165)
        self.assertEqual(len(modes(8,"c3")),57)
        self.assertEqual(len(modes(9,"central")),95)
        self.assertEqual(len(modes(10,"c2")),146)
        self.assertEqual(len(modes(11,"central")),161)

    def test_orbit_merge_and_demotion_preserve_mass(self):
        X=np.array([[.2,.1,.4],[.4,.1,.5]])
        W=np.array([.4,.6])
        K=np.array([3,3])
        x,w,k=merge(X,W,K,(0,0,-1,np.eye(3)))
        self.assertEqual(k.sum(),4)
        self.assertAlmostEqual(w.sum(),1)
        np.testing.assert_allclose(x[0,:2],0)
        nodes,weights=expand("cylinder",x,w,k,"c3")
        u,v,m=compress(dict(nodes=nodes,weights=weights),"c3")
        self.assertEqual(m.sum(),4)
        np.testing.assert_allclose(v,w)

    def test_polar_jacobian_and_center_demotion(self):
        X=np.array([[.2,.3,.5],[-.2,.1,.7],[.0,.0,.3]])
        W=np.array([.3,.4,.3])
        S=PolarSystem(5,X,W,np.array([2,2,1]),"c2",1e-7)
        p=S.p[S.mask]
        _,J=S.evaluate(p,True)
        Jn=approx_derivative(lambda t:S.evaluate(t,False)[0],p)
        np.testing.assert_allclose(J,Jn,rtol=1e-6,atol=5e-8)
        y,w,k=merge(X[:2],W[:2],np.array([2,2]),(0,0,-2,np.eye(3)))
        np.testing.assert_allclose(y[0],0)
        self.assertEqual(k.sum(),3)
        self.assertAlmostEqual(w.sum(),.7)

    def test_adaptive_orbit_fade_mass_conservation(self):
        X=np.array([[.2,.1,.4],[.4,.1,.5],[.1,.3,.2]])
        W=np.array([.2,.3,.5])
        K=np.array([2,2,2])
        y,w,norm,it=fade_fit("cylinder",1,X,W,K,"central",0,time.monotonic()+2,50,1e-7,True)
        self.assertIsNotNone(y)
        self.assertLess(norm,3e-13)
        self.assertAlmostEqual(w.sum(),1.)

    def test_cone_polar_gradient_and_split_conservation(self):
        X=np.array([[.2,.3,.5],[-.2,.1,.7],[.01,.01,.3]])
        W=np.array([.3,.4,.3])
        S=ConePolar(5,X,W,1e-5)
        p=S.p
        _,J=S.evaluate(p,True)
        Jn=approx_derivative(lambda t:S.evaluate(t,False)[0],p)
        np.testing.assert_allclose(J,Jn,rtol=1e-6,atol=5e-8)
        y,w=split(X,W,7,42)
        self.assertAlmostEqual(w.sum(),W.sum())
        np.testing.assert_allclose(w@y,W@X,atol=1e-14)
        self.assertTrue(np.all(np.linalg.norm(y[:,:2],axis=1)<y[:,2]))

if __name__=="__main__":
    unittest.main()
