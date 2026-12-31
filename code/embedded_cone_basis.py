"""Normalized Cartesian gradients of solid cone Zernike--Jacobi polynomials."""

import numpy as np
from numba import njit
from cone_tw_gap import jacobi


@njit(cache=True)
def cone_basis(points, modes, n):
    V = np.empty((len(modes), len(points)))
    G = np.empty((len(modes), len(points), 3))
    for i in range(len(points)):
        x, y, z = points[i]
        u, v = x / z, y / z
        t = 2 * (u*u + v*v) - 1
        q = 2*z - 1
        powers = np.ones(n+1)
        complex_powers = np.ones(n+1, np.complex128)
        P = np.zeros((n+1,n+1))
        D = np.zeros_like(P)
        H = np.zeros_like(P)
        E = np.zeros_like(P)
        for m in range(1,n+1):
            powers[m] = powers[m-1]*z
            complex_powers[m] = complex_powers[m-1]*complex(u,v)
        for m in range(n+1):
            jacobi((n-m)//2,0,m,t,P[m],D[m])
            jacobi(n-m,0,2*m+2,q,H[m],E[m])
        for row in range(len(modes)):
            m,j,k,d,s = modes[row]
            p = complex_powers[m]
            dp = m*complex_powers[max(m-1,0)]
            ar = p.imag if s else p.real
            ax = dp.imag if s else dp.real
            ay = dp.real if s else -dp.imag
            norm = np.sqrt((d+1)*(2 if m else 1)*(2*k+2*d+3)/3.)
            f = norm*P[m,j]*ar
            height = powers[d]*H[d,k]
            Value = f*height
            du = norm*(ax*P[m,j]+4*u*ar*D[m,j])*height
            dv = norm*(ay*P[m,j]+4*v*ar*D[m,j])*height
            dz = f*(d*powers[max(d-1,0)]*H[d,k]+2*powers[d]*E[d,k])
            V[row,i] = Value
            G[row,i,0] = du/z
            G[row,i,1] = dv/z
            G[row,i,2] = dz-(du*u+dv*v)/z
    return V,G
