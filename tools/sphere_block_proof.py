"""Lower-workspace Krawczyk proof for full (non-symmetric) S² systems.

The complete harmonic system is retained. A pivoted LU of the transpose
selects a square subsystem of variables (not equations), and its inverse
B is merely a proposal for the chart map u = u0+Bv. A strict interval
self-map in v proves F=0; the unselected variables remain fixed.

Memory: retain one binary64 Jacobian midpoint and one outward-rounded
binary32 radius per entry. Rectangular LU and square inverse are temporary;
only the inverse is retained. Rigorous centre row norms are computed in
blocks, using |J||B|1 and Jr|B|1 rather than allocating square error
products. Analytic Jacobian variation is summed against the upper row sums
of |B|, so no dense variation matrix or second inverse is needed.
"""
import math
from pathlib import Path
import sys
import numpy as np
from scipy.linalg.lapack import dgetrf,dgetri,dgetri_lwork

BLOCK=64


def estimate_bytes(rows,unknowns,n,reps):
    # Peak during column-pivot LU and inversion: midpoint (8), radius (4),
    # transposed LU (8), square inverse (8), plus blocked products.
    # Harmonic recurrence is streamed, retaining bounded columns only.
    dense=20*rows*unknowns+8*rows*rows
    blocks=96*BLOCK*max(rows,unknowns)
    harmonics=128*(n+1)*reps+32*reps*(n+1) # interval columns and exact streaming scratch
    return dense+blocks+harmonics+256*1024**2


def memory_fits(rows,unknowns,n,reps):
    code_dir=str(Path(__file__).resolve().parents[1]/"code")
    if code_dir not in sys.path:sys.path.insert(0,code_dir)
    try:
        from search_memory import available_ram_bytes
        free=available_ram_bytes()
    except ImportError:
        free=None
    need=estimate_bytes(rows,unknowns,n,reps)
    return (free is not None and need<=free//2),need,free


def outward_radius32(rad):
    """Compress positive interval radii without ever rounding them down."""
    rad=np.asarray(rad,dtype=np.float64)
    if np.any(rad<0) or not np.isfinite(rad).all():raise ValueError("invalid interval radius")
    out=rad.astype(np.float32)
    # nextafter upward only when needed; exact zero stays zero.
    bad=out.astype(np.float64)<rad
    out[bad]=np.nextafter(out[bad],np.float32(np.inf))
    if not np.isfinite(out).all():raise ValueError("interval radius cannot be compressed")
    return out


def column_inverse(J):
    """Choose variables using row pivots of J^T and return square inverse.

    The first k rows of P J^T contain the selected variables. Their LU
    factors are precisely the leading square factors from the rectangular
    factorization. dgetri with identity pivots inverts that square; transpose
    to obtain B for J[:,free]. All numerical choices are validated by the
    later rigorous row-norm enclosure.
    """
    k,m=J.shape
    if k>m:return None,None
    lu,piv,info=dgetrf(np.array(J.T,order="F",copy=True),overwrite_a=True)
    if info!=0:return None,None
    order=np.arange(m)
    for i,j in enumerate(piv):order[i],order[j]=order[j],order[i]
    free=order[:k].copy()
    a=np.array(lu[:k,:],order="F",copy=True)
    del lu
    lwork,info=dgetri_lwork(k)
    if info!=0:return None,None
    inv,info=dgetri(a,np.arange(k,dtype=np.intc),lwork=int(lwork),overwrite_lu=True)
    if info!=0:return None,None
    B=inv.T
    if not np.isfinite(B).all():return None,None
    return free,B


def row_sums_abs(B,vr):
    out=np.empty(B.shape[0])
    for i in range(0,len(B),BLOCK):
        s=np.sum(np.abs(B[i:i+BLOCK]),axis=1)
        out[i:i+BLOCK]=vr.up(s*(1.0+vr.gamma(B.shape[1]+2))+B.shape[1]*vr.TINY)
    return out


def bounded_dot(A,b,vr):
    """Upper bound of nonnegative dot products (all operands nonnegative)."""
    return vr.up((A@b)*(1.0+vr.gamma(A.shape[-1]+2))+A.shape[-1]*vr.TINY)


def centre_rows(J,Jr,free,B,sB,vr):
    """Rigorous infinity-norm row bounds for I - (J ± Jr)B.

    Midpoint product rounding and matrix-radius contributions are summed
    algebraically using row sums of |B|. They are at least the sum of the
    conventional elementwise interval product bounds, up to explicit
    outward rounding of the accumulation.
    """
    k=len(J);out=np.empty(k)
    for i in range(0,k,BLOCK):
        stop=min(k,i+BLOCK);A=J[i:stop][:,free];Ar=Jr[i:stop][:,free].astype(np.float64)
        P=A@B
        # The diagonal subtraction itself is rounded; enclose it.
        ii=np.arange(stop-i); jj=np.arange(i,stop)
        diag=vr.up(np.abs(1.0-P[ii,jj]))
        np.abs(P,out=P);P[ii,jj]=diag
        mid=vr.up(np.sum(P,axis=1)*(1.0+vr.gamma(k+2))+k*vr.TINY)
        a=bounded_dot(np.abs(A),sB,vr)
        r=bounded_dot(Ar,sB,vr)
        # Standard dot-product rounding gamma(k) for midpoint products;
        # k output entries each may carry k*Tiny underflow allowance.
        t=vr.up(mid+vr.up(vr.gamma(k)*a))
        t=vr.up(t+r)
        out[i:stop]=vr.up(t+2*k*k*vr.TINY)
    return out


def variation_rows(rho,sA,R,Wr,counts,cn,tcol,ls,vr):
    # Same pointwise variation bounds as the standard spherical proof,
    # accumulated by coefficient (Gk, Hk) instead of forming dense V.
    Gk=ls*np.sqrt((2.0*ls+1.0)/(4.0*math.pi))*(1.0+1e-9)**2
    Hk=(1.12*ls*ls+3.4*ls)*np.sqrt((2.0*ls+1.0)/(4.0*math.pi))*(1.0+1e-9)**2
    dW=vr.up(rho*sA[:R]);dT=np.zeros((R,2));sT=np.zeros((R,2))
    for (i,j),idx in tcol.items():
        dT[i,j]=vr.up(rho*sA[idx]);sT[i,j]=sA[idx]
    ct=vr.up(np.sum(cn*dT,axis=1)*(1.0+vr.gamma(4))+2*vr.TINY)
    if np.any(ct>0.05):return None
    # Positive terms with explicit outward arithmetic. Factor the same
    # Gk/Hk coefficients as the dense V formula.
    def mul(a,b):return vr.up(a*b+vr.TINY)
    def total(a):
        return vr.up(np.sum(a)*(1.0+vr.gamma(a.size+2))+a.size*vr.TINY)
    a0=total(mul(mul(counts,ct),sA[:R]))
    a1=total(mul(mul(mul(counts[:,None],dW[:,None]),cn),sT))
    a=mul(1.06,vr.up(a0+a1))
    wabs=vr.up(np.abs(Wr)*(1.0+3e-16))
    b=total(mul(mul(mul(mul(counts[:,None],vr.up(wabs+dW)[:,None]),cn),ct[:,None]),sT))
    bound=mul(1.0002,vr.up(mul(Gk,a)+mul(Hk,b)))
    # Retain the standard elementwise V's Tiny allowance per column.
    tiny=mul(vr.TINY,vr.up(1.0+total(sA)))
    return vr.up(bound+tiny)


def certify(J,Jr,Flo,Fhi,lrow,reps,R,counts,tcol,Wr,X,W,vr,debug=None):
    k,m=J.shape
    free,B=column_inverse(J)
    if free is None:return dict(proved=False,reason="blocked Jacobian inverse proposal failed")
    sB=row_sums_abs(B,vr)
    sA=np.zeros(m);sA[free]=sB
    Q=centre_rows(J,Jr,free,B,sB,vr)
    if not np.isfinite(Q).all():return dict(proved=False,reason="nonfinite blocked Krawczyk enclosure")
    Fabs=vr.up(np.maximum(np.abs(Flo),np.abs(Fhi)))
    fm=0.5*Flo+0.5*Fhi
    cn=np.zeros((R,2))
    for i,q in enumerate(reps):
        for j,c in enumerate(q["c"]):cn[i,j]=float(vr.up(np.linalg.norm(c)*(1.0+1e-12)))
    rho=float(vr.up(max(1.02*float(Fabs.max()),1e-300)))
    if debug is not None:debug.update(blocked=True,free=free,sA=sA,Qrow=Q)
    for _ in range(120):
        V=variation_rows(rho,sA,R,Wr,counts,cn,tcol,lrow,vr)
        if V is None:break
        row=vr.up(Q+V)
        need=vr.up(Fabs+vr.up(rho*row))
        if np.all(need<rho):
            dw=vr.up(rho*sA[:R])
            wlo=vr.dn(Wr*(1.0-3e-16));whi=vr.up(Wr*(1.0+3e-16))
            pos=bool(np.all(vr.dn(wlo-dw)>0));neg=bool(np.any(vr.up(whi+dw)<0))
            stored_dev=0.0
            for q in reps:
                for key,j in zip(q["keys"],q["members"]):
                    stored_dev=max(stored_dev,float(np.linalg.norm(np.array(key)/np.linalg.norm(np.array(key))-X[j])))
                for j in q["members"]:stored_dev=max(stored_dev,abs(W[j]-q["w"]))
            dist=float(vr.up(rho*float(sA.max())*2.0+stored_dev+4e-16))
            return dict(proved=True,r=rho,equations=k,unknowns=m,dist=dist,pos=pos,neg=neg,inside=True,outside=False,
                        weights_proved="P" if pos else ("N" if neg else "?"),
                        quality_proved=("P" if pos else ("N" if neg else "?"))+"I")
        rho*=1.25
        if rho>1e-3 or np.max(row)>=1.0:break
    return dict(proved=False,reason="blocked Krawczyk test failed (res %.1e, centre row norm %.2e)"%(float(Fabs.max()),float(Q.max())),
                _nw=(B,fm,tcol,free))
