"""Cached native normalized spherical harmonic recurrences.

The functions evaluate the actual optimization basis and analytic derivatives.
They use no fast-math reassociation and do not replace the independent
SciPy harmonic/monomial verification of accepted rules.
"""
import math
from functools import lru_cache
import numpy as np
from atlas_kernels import compiled


@lru_cache(maxsize=32)
def coefficients(n):
    """Normalized associated-Legendre recurrence coefficients."""
    diag=np.zeros(n+1)
    first=np.zeros(n+1)
    a=np.zeros((n+1,n+1))
    b=np.zeros((n+1,n+1))
    for m in range(n+1):
        if m:
            diag[m]=-math.sqrt((2*m+1)/(2*m))
        first[m]=math.sqrt(2*m+3)
        for l in range(m+2,n+1):
            a[l,m]=math.sqrt((4*l*l-1)/(l*l-m*m))
            b[l,m]=math.sqrt(((2*l+1)*((l-1)*(l-1)-m*m))/((2*l-3)*(l*l-m*m)))
    return diag,first,a,b


def _real_rows(theta,phi,n,offsets,diag,first,a,b,orthonormal,gradient,values,dt,dp):
    """Real interleaved Y_lm, d_theta and d_phi, point-major outputs."""
    for i in range(len(theta)):
        th=theta[i];ph=phi[i]
        z=math.cos(th);sz=math.sin(th)
        eph=complex(math.cos(ph),math.sin(ph))
        # SciPy's real-colatitude convention uses |sin(theta)|. Preserve
        # that extension for direct callers outside the physical interval.
        xy=abs(sz)*eph
        dxy=(z if sz>=0 else -z)*eph
        d0=complex(1/math.sqrt(4*math.pi),0)
        dd0=0j
        for m in range(n+1):
            if m:
                dd0=diag[m]*(dxy*d0+xy*dd0)
                d0=diag[m]*xy*d0
            c0=0j;dc0=0j
            c1=d0;dc1=dd0
            factor=math.sqrt(2.) if orthonormal and m else 1.
            for l in range(m,n+1):
                if l==m:
                    pass
                elif l==m+1:
                    c0=c1
                    dc0=dc1
                    dc1=first[m]*(-sz*c1+z*dc1)
                    c1=first[m]*z*c1
                else:
                    c2=a[l,m]*z*c1-b[l,m]*c0
                    dc2=a[l,m]*(-sz*c1+z*dc1)-b[l,m]*dc0
                    c0,c1=c1,c2
                    dc0,dc1=dc1,dc2
                off=offsets[l]
                if off<0:
                    continue
                j=off+max(0,2*m-1)
                values[i,j]=factor*c1.real
                if m:
                    values[i,j+1]=factor*c1.imag
                if gradient:
                    dt[i,j]=factor*dc1.real
                    dp[i,j]=-factor*m*c1.imag
                    if m:
                        dt[i,j+1]=factor*dc1.imag
                        dp[i,j+1]=factor*m*c1.real


real_rows_fast=compiled(_real_rows)


def real_rows(n,central,theta,phi,gradient=False,orthonormal=True):
    """Return real interleaved values and derivatives in degree-first order."""
    offsets=np.full(n+1,-1,dtype=np.int64)
    k=0
    for l in range(0,n+1,2 if central else 1):
        offsets[l]=k
        k+=2*l+1
    t=np.ascontiguousarray(theta,dtype=np.float64)
    p=np.ascontiguousarray(phi,dtype=np.float64)
    v=np.empty((len(t),k))
    dt=np.empty_like(v) if gradient else np.empty((0,0))
    dp=np.empty_like(v) if gradient else np.empty((0,0))
    kernel=real_rows_fast or _real_rows
    kernel(t,p,n,offsets,*coefficients(n),orthonormal,gradient,v,dt,dp)
    return v.T.copy(),dt.T.copy(),dp.T.copy()


def _octahedral(X,n,perms,diag,first,a,b,ret):
    """Angular Y and Cartesian gradients averaged over coordinate permutations.

    For invariance under all sign changes, only real m divisible by 4 and
    even l are retained; permutation averaging gives the remaining
    octahedral projection. Scale is sqrt(4*pi), and nonzero m sqrt(2).
    """
    for i in range(len(X)):
        rad=math.sqrt(X[i,0]**2+X[i,1]**2+X[i,2]**2)
        if rad==0:
            ret[0,0,i,0]=1.
            continue
        for p in range(len(perms)):
            ip,jp,kp=perms[p,0],perms[p,1],perms[p,2]
            x,y,z=X[i,ip]/rad,X[i,jp]/rad,X[i,kp]/rad
            xy=complex(x,y)
            d0=1.+0j;dx0=0j;dy0=0j
            for m in range(n+1):
                if m:
                    dx0=diag[m]*(d0+xy*dx0)
                    dy0=diag[m]*(1j*d0+xy*dy0)
                    d0=diag[m]*xy*d0
                if m%4:
                    continue
                c0=0j;gx0=0j;gy0=0j;gz0=0j
                c1=d0;gx1=dx0;gy1=dy0;gz1=0j
                factor=(math.sqrt(2.) if m else 1.)/len(perms)
                for l in range(m,n+1):
                    if l==m:
                        pass
                    elif l==m+1:
                        c0,gx0,gy0,gz0=c1,gx1,gy1,gz1
                        c1=first[m]*z*c1
                        gx1=first[m]*z*gx1
                        gy1=first[m]*z*gy1
                        gz1=first[m]*c0
                    else:
                        al=a[l,m];bl=b[l,m]
                        c2=al*z*c1-bl*c0
                        gx2=al*z*gx1-bl*gx0
                        gy2=al*z*gy1-bl*gy0
                        gz2=al*(c1+z*gz1)-bl*gz0
                        c0,c1=c1,c2
                        gx0,gx1=gx1,gx2
                        gy0,gy1=gy1,gy2
                        gz0,gz1=gz1,gz2
                    if l%2:
                        continue
                    ret[l//2,m//4,i,0]+=factor*c1.real
                    dot=x*gx1.real+y*gy1.real+z*gz1.real
                    ret[l//2,m//4,i,1+ip]+=factor*(gx1.real-x*dot)/rad
                    ret[l//2,m//4,i,1+jp]+=factor*(gy1.real-y*dot)/rad
                    ret[l//2,m//4,i,1+kp]+=factor*(gz1.real-z*dot)/rad


octahedral_fast=compiled(_octahedral)


def octahedral(X,n,perms):
    """All even-degree angular blocks in one traversal of the same nodes."""
    ret=np.zeros((n//2+1,n//4+1,len(X),4))
    kernel=octahedral_fast or _octahedral
    kernel(np.ascontiguousarray(X,dtype=np.float64),n,perms,*coefficients(n),ret)
    return ret
