"""Normalized Cartesian Dubiner--Legendre basis for an unrestricted prism."""

import numpy as np
from scipy.special import eval_jacobi, eval_legendre


def prism_basis(x, degree):
    p, q, z = x.T
    h = 1-q
    u = 2*p/h-1
    v = 2*q-1
    indices = np.array([(i,d-i,d,k) for d in range(degree+1)
                        for k in range(degree-d+1) for i in range(d+1)])
    i,j,d,k = indices.T[:,:,None]
    t = eval_jacobi(i,0,0,u)
    a = eval_jacobi(j,2*i+1,0,v)
    dt = np.where(i>0,(i+1)/2*eval_jacobi(np.maximum(i-1,0),1,1,u),0)
    da = np.where(j>0,(j+2*i+2)/2*eval_jacobi(np.maximum(j-1,0),2*i+2,1,v),0)
    ht = eval_legendre(k,z)
    dh = np.where(k>0,(k+1)/2*eval_jacobi(np.maximum(k-1,0),1,1,z),0)
    scale = np.sqrt((2*i+1)*(d+1)*(2*k+1))*h**i
    F = scale*t*a*ht
    G = np.stack((scale*a*dt*2/h*ht,
                  scale*(2*t*da+a*(dt*2*p/h**2-i*t/h))*ht,
                  scale*t*a*dh),axis=2)
    return F,G
