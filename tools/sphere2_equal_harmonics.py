"""Complete real S² harmonic moments and analytic jets in normalized charts.

For trivial symmetry, the full orthonormal harmonic system (constant omitted),
and for central inversion its even-degree subspace, replace the ill-conditioned monomial quotient basis, without changing its
span. The solid-harmonic recurrence and exact normalizations are shared with
the fixed-node interpolation certificate. Arb interval arithmetic encloses
all coordinate derivatives on the entire selected chart box.
"""
from fractions import Fraction as F
import flint
from sphere_fixed_interpolation_proof import setup_rows

A=flint.arb

def ar(x):
    if isinstance(x,F):
        return A(x.numerator)/A(x.denominator)
    return A(x)


def jets(p,q,axes,rows,coeff):
    """Values and d/dq_k of normalized real harmonics, matching setup_rows."""
    X,Y,Z=q
    S=sum(x*x for x in q)
    if not S>0:
        raise ValueError('invalid harmonic chart')
    inv=1/S.sqrt()
    rpow=[A(1)]
    for _ in range(p):
        rpow.append(rpow[-1]*inv)
    vals=[]
    derivs=[]
    re,im=A(1),A(0)
    dre=[A(0) for _ in axes]
    dim=[A(0) for _ in axes]
    idx=0
    for m in range(p+1):
        last,T=A(0),A(1)
        dl=[A(0) for _ in axes]
        dT=[A(0) for _ in axes]
        for l in range(m,p+1):
            for P,dP in [(re,dre)]+([(im,dim)] if m else []):
                scale=rpow[l]*coeff[idx]
                PT=P*T
                vals.append(scale*PT)
                derivs.append([scale*(dp*T+P*dt-l*PT*q[k]/S) for dp,dt,k in zip(dP,dT,axes)])
                idx+=1
            alpha=(2*l+1)
            beta=(l+m)*(l-m)
            nextT=alpha*Z*T-beta*S*last
            nextd=[alpha*(int(k==2)*T+Z*dt)-beta*(2*q[k]*last+S*dlast) for k,dt,dlast in zip(axes,dT,dl)]
            last,T=T,nextT
            dl,dT=dT,nextd
        re2,im2=re*X-im*Y,re*Y+im*X
        dre2=[dr*X+re*int(k==0)-di*Y-im*int(k==1) for dr,di,k in zip(dre,dim,axes)]
        dim2=[dr*Y+re*int(k==1)+di*X+im*int(k==0) for dr,di,k in zip(dre,dim,axes)]
        re,im=re2,im2
        dre,dim=dre2,dim2
    if idx!=len(rows):
        raise ValueError('incomplete harmonic basis')
    return vals,derivs


def evaluate(p,reps,rows,coeff,rad=F(0),active=None,row_indices=None):
    """Fixed mean weights. Freeze unused chart variables exactly."""
    n=len(reps)
    M=2*n
    indices=list(range(1,len(rows))) if row_indices is None else row_indices
    K=len(indices)
    S=[A(0) for _ in range(K)]
    J=[[A(0) for _ in range(M)] for _ in range(K)]
    for j,(p0,axes,_) in enumerate(reps):
        q=[ar(v) for v in p0]
        for k,axis in enumerate(axes):
            if active is None or 2*j+k in active:
                q[axis]+=A(0,ar(rad))
        vals,dv=jets(p,q,axes,rows,coeff)
        # Each free orbit has the same size (1 or 2 here); all selected
        # harmonics and their representative-chart derivatives are
        # invariant under the group, so the orbit mean is the rep mean.
        for i,jrow in enumerate(indices):
            S[i]+=vals[jrow]/n
            for k in range(2):
                J[i][2*j+k]=dv[jrow][k]/n
    return flint.arb_mat([[v] for v in S]),flint.arb_mat(J)
