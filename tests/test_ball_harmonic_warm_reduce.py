"""Numerical cross-check of the native angular recurrence against SciPy."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
import ball_harmonic_warm_reduce as solver

import shutil
import unittest

@unittest.skipUnless(shutil.which("cc"),"C99 compiler required for native recurrence")
class BallHarmonicWarmReduceTests(unittest.TestCase):
    def test_native_invariants_against_scipy(self):
        x=np.array([[.12,.2,.3],[.81,.1,.2],[.4,.4,.4],[0.,0.,.75],[.5,.5,0.]])
        fast,grad=solver.averaged_fast(x)
        ref,refgrad=solver.averaged(x)
        np.testing.assert_allclose(fast,ref,rtol=5e-12,atol=5e-12)
        np.testing.assert_allclose(grad,refgrad,rtol=5e-11,atol=1e-10)

    def test_native_invariant_gradient(self):
        x=np.array([[.12,.2,.3],[.81,.1,.2],[.4,.4,.4],[0.,0.,.75]])
        delta=1e-6
        f,g=solver.averaged_fast(x)
        for k in range(3):
            q=x.copy();r=x.copy();q[:,k]+=delta;r[:,k]-=delta
            fq,_=solver.averaged_fast(q);fr,_=solver.averaged_fast(r)
            np.testing.assert_allclose((fq-fr)/(2*delta),g[:,:,k],rtol=2e-6,atol=2e-6)

if __name__=="__main__":unittest.main()
