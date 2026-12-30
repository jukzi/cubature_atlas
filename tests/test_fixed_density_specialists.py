"""Prescribed density, analytic/complex-step Jacobians and real Numba hot paths."""
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"tools")]
import fixed_weight_design_search as disk
import facet_theoretical_search as facet
import cubature_atlas as basis
import build_atlas as atlas

class FixedDensityTests(unittest.TestCase):
    def assert_jacobian(self,calc,p):
        rng=np.random.default_rng(42);d=rng.normal(size=p.shape);d/=np.linalg.norm(d)
        f,J=calc(p);h=1e-6
        numeric=(calc(p+h*d)[0]-calc(p-h*d)[0])/(2*h)
        np.testing.assert_allclose(J@d.ravel(),numeric,rtol=3e-7,atol=2e-8)

    def test_facet_fixed_density_jacobian(self):
        for dom in ("prism","pyramid"):
            b=basis.Basis(dom,5,check_ortho=False)
            p=facet.starter(dom,40,12)
            self.assert_jacobian(lambda q:facet.residual_jac(b,q),p)
            X,W,*_=facet.arrays(b,p)
            self.assertLess(atlas.theoretical_weight_deviation(dom,X,W),1e-14)
        if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA")=="1":
            self.assertTrue(basis._NUMBA_PRODUCT.nopython_signatures)

    def test_disk_small_exact_fit(self):
        X=disk.search_disk(5,True,5)
        W=np.sqrt(1-(X*X).sum(1));W*=np.pi/W.sum()
        self.assertLess(atlas.moment_residual("disk",5,X,W),atlas.RES_TOL)
        self.assertLess(atlas.theoretical_weight_deviation("disk",X,W),1e-14)

if __name__=="__main__":unittest.main()
