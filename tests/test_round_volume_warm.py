"""Small regressions for analytic warm cylinder/cone moment fitting."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize._numdiff import approx_derivative

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from round_volume_warm import System, modes, merge, transforms, compress, expand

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

if __name__=="__main__":
    unittest.main()
