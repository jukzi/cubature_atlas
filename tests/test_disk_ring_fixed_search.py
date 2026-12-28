"""Analytic rotational-invariant moment derivatives and exact bounds."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from disk_ring_fixed_search import values,expand
from disk_fixed_weight_bounds import bounds


def test_derivatives():
    rng=np.random.default_rng(42)
    r=rng.uniform(.25,.95,9)
    theta=rng.uniform(-np.pi,np.pi,len(r))
    for mode in ("EQW","TW"):
        f,A,B=values(r,theta,26,mode,51)
        h=1e-6
        dr=rng.normal(size=len(r))
        dt=rng.normal(size=len(r))
        fp,*_=values(r+h*dr,theta+h*dt,26,mode,51)
        fm,*_=values(r-h*dr,theta-h*dt,26,mode,51)
        np.testing.assert_allclose((fp-fm)/(2*h),A@dr+B@dt,rtol=3e-6,atol=2e-7)


def test_product_and_bounds():
    r=np.sqrt(np.array([.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)]))
    X,W=expand(r,np.array([0.,1.]),8,"EQW")
    assert len(W)==16
    np.testing.assert_allclose(W@np.sum(X*X,axis=1),np.pi/2,atol=1e-14)
    assert bounds()[:2]==(2275,4032)
