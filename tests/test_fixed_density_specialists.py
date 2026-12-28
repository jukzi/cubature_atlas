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
import disk_theoretical_search as disk
import facet_theoretical_search as facet
import cubature_atlas as basis
import build_atlas as atlas

class FixedDensityTests(unittest.TestCase):
    def assert_jacobian(self,calc,p):
        rng=np.random.default_rng(42);d=rng.normal(size=p.shape);d/=np.linalg.norm(d)
        f,J=calc(p);h=1e-6
        numeric=(calc(p+h*d)[0]-calc(p-h*d)[0])/(2*h)
        np.testing.assert_allclose(J@d.ravel(),numeric,rtol=3e-7,atol=2e-8)

    def test_disk_fixed_density_jacobian(self):
        for paired in (True,False):
            p=disk.start(26,paired,np.random.default_rng(11),1)
            rows=disk.indices(7,paired)
            self.assert_jacobian(lambda q:disk.residual_jac(rows,q),p)
            f,J=disk.residual_jac(rows,p)
            with patch.object(disk,"tables_fast",None):
                f2,J2=disk.residual_jac(rows,p)
            np.testing.assert_allclose(f,f2,rtol=1e-13,atol=1e-13)
            np.testing.assert_allclose(J,J2,rtol=1e-13,atol=1e-13)
            X,W=disk.expand(p,paired)
            self.assertLess(atlas.theoretical_weight_deviation("disk",X,W),1e-14)
        if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA")=="1":
            self.assertTrue(disk.tables_fast.nopython_signatures)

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
        p=disk.start(14,True,np.random.default_rng(42),0)
        q,e=disk.fit(disk.indices(3,True),p,time.monotonic()+10)
        self.assertLess(e,1e-12)
        self.assertIsNotNone(disk.valid(3,q,True))

if __name__=="__main__":unittest.main()
