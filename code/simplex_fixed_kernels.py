"""Numba orthogonal polynomial kernels for fixed-weight simplex solvers."""
import math
import numpy as np
from atlas_kernels import compiled


def _homogeneous(alpha,u,v,nmax,out):
    out[0]=1.
    if nmax:
        out[1]=(alpha+1)*v+(alpha+2)*(u-v)/2
    for n in range(1,nmax):
        a1=2*(n+1)*(n+alpha+1)*(2*n+alpha)
        a2=(2*n+alpha+1)*alpha*alpha
        a3=(2*n+alpha)*(2*n+alpha+1)*(2*n+alpha+2)
        a4=2*(n+alpha)*n*(2*n+alpha+2)
        out[n+1]=((a2*v+a3*u)*out[n]-a4*v*v*out[n-1])/a1


homogeneous_fast=compiled(_homogeneous)
_hom_impl=homogeneous_fast or _homogeneous


def _tetra_raw(X,n,F):
    # Lexicographic (i,j,k) order exactly matches the Python dictionary.
    q=np.empty(n+1,dtype=X.dtype)
    r2=np.empty(n+1,dtype=X.dtype)
    pk=np.empty((n+1,n+1),dtype=X.dtype)
    for p in range(len(X)):
        x,y,z=X[p,0],X[p,1],X[p,2]
        v1=1-y-z;u1=2*x-v1
        v2=1-z;u2=2*y-v2
        w=2*z-1
        _hom_impl(0,u1,v1,n,q)
        for t in range(n+1):
            _hom_impl(2*t+2,w,1.,n-t,pk[t])
        at=0
        for i in range(n+1):
            _hom_impl(2*i+1,u2,v2,n-i,r2)
            for j in range(n-i+1):
                base=q[i]*r2[j]
                for k in range(n-i-j+1):
                    F[at,p]=base*pk[i+j,k]
                    at+=1


tetra_raw_fast=compiled(_tetra_raw)


def tetra_raw(X,n):
    X=np.ascontiguousarray(X)
    K=(n+1)*(n+2)*(n+3)//6
    F=np.empty((K,len(X)),dtype=X.dtype)
    (tetra_raw_fast or _tetra_raw)(X,n,F)
    return F


def _dubiner_blocks(lam,w,d,slots,imag,out):
    """Sum triangular Dubiner rows by orbit, or globally, without dense slot arrays.

    Inputs can be complex for the legacy complex-step Jacobian. Arithmetic
    uses the same normalizations and recurrence as dubiner_rows.
    """
    for p in range(len(lam)):
        weight=w[p]
        if weight==0:
            continue
        l1=lam[p,0]
        s=1-l1
        xi=(lam[p,1]-lam[p,2])/s
        t=1-2*s
        pm=1.
        pol=xi
        spow=1.
        at=0
        col=p//slots
        for i in range(d+1):
            if i>=2:
                pn=((2*i-1)*xi*pol-(i-1)*pm)/i
                pm,pol=pol,pn
                pi=pol
            elif i==0:
                pi=1.
            else:
                pi=xi
            base=pi*spow
            alpha=2*i+1
            q0=1.
            q1=(alpha+1)+(alpha+2)*(t-1)/2
            for j in range(d-i+1):
                if j==0:
                    val=q0
                elif j==1:
                    val=q1
                else:
                    n=j-1
                    A=2*(n+1)*(n+alpha+1)*(2*n+alpha)
                    B=(2*n+alpha+1)*((2*n+alpha+2)*(2*n+alpha)*t+alpha*alpha)
                    C=2*(n+alpha)*n*(2*n+alpha+2)
                    q2=(B*q1-C*q0)/A
                    q0,q1=q1,q2
                    val=q1
                if i or j:
                    v=val*base*math.sqrt((2*i+1)*(i+j+1.))
                    out[at,col]+=(v.imag if imag else v.real)*weight
                    at+=1
            spow*=s


dubiner_blocks_fast=compiled(_dubiner_blocks)


def dubiner_blocks(lam,w,d,slots,imag=False):
    K=(d+1)*(d+2)//2-1
    out=np.zeros((K,len(lam)//slots))
    (dubiner_blocks_fast or _dubiner_blocks)(np.ascontiguousarray(lam),np.ascontiguousarray(w),d,slots,imag,out)
    return out
