"""Orthogonal moment and differential checks for fixed pyramid orbit refits."""
import sys
import time
from pathlib import Path
import numpy as np
from scipy.special import roots_jacobi
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import pyramid_fixed_orbit_refit as search

def test_pyramid_basis():
    system=search.System(5)
    u,w=np.polynomial.legendre.leggauss(6)
    zz,wz=roots_jacobi(6,2,0)
    z=(zz+1)/2
    A,B,Z=np.meshgrid(u,u,z,indexing='ij')
    weights=np.einsum('i,j,k->ijk',w,w,wz).ravel()
    F,*_=system.evaluate(A.ravel(),B.ravel(),Z.ravel())
    avg=F@weights/weights.sum()
    assert abs(avg[0]-1)<1e-14
    assert np.max(abs(avg[1:]))<1e-13
    a,b,z=np.array([.27,.41]),np.array([.39,.62]),np.array([.21,.53])
    F,Da,Db,Dz=system.evaluate(a,b,z)
    for i,D in enumerate((Da,Db,Dz)):
        x=[a.copy(),b.copy(),z.copy()]
        x[i]+=1e-6
        hi=system.evaluate(*x)[0]
        x[i]-=2e-6
        lo=system.evaluate(*x)[0]
        assert np.max(abs((hi-lo)/2e-6-D))<1e-7
