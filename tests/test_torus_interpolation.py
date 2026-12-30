import sys
import unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"),str(ROOT/"tools")]
import interpolatory_search as search

class TorusInterpolationTest(unittest.TestCase):
    def test_complete_fourier_basis(self):
        for degree in (3, 10, 11, 14, 15):
            v = np.arange(2*degree+3)*2*np.pi/(2*degree+3)
            u,v = np.meshgrid(v,v)
            p = np.c_[u.ravel(),v.ravel()]
            w = (2+np.cos(p[:,1]))/(2*len(p))
            A,rhs = search.interp.torus_basis(degree,p)
            self.assertEqual(len(A),search.interp.space_dimension("torus",degree))
            np.testing.assert_allclose((A*w)@A.T,np.eye(len(A)),atol=2e-13)
            np.testing.assert_allclose(A@w,rhs,atol=2e-13)
