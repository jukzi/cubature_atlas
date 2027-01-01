"""Verified fixed-node Gaussian interpolation with a streamed Arb basis.

For H_e the product of Hermite polynomials orthonormal under the probability
measure exp(-|x|^2)/pi^(d/2), the exact moments are pi^(d/2) for e=0 and zero
otherwise. With the stored rational nodes fixed, solve for relative weight
corrections using A[e,i] = H_e(x_i) * w_i. A strict Neumann-series bound on
I-C A proves invertibility and encloses the correction to the exact weights.
The approximate inverse C is only a preconditioner; Arb and the existing
outward BLAS product bounds certify all quantities used in the proof.
"""
import itertools
import math
from fractions import Fraction

import numpy as np
from scipy.linalg import inv

MODE = 'arb-gaussian-interpolatory'
COLUMN_BLOCK = 128


def prove_interpolatory(n, d, Xq, Wq):
    from flint import arb, arb_mat, fmpq, ctx
    import verify_rigorous as V
    from add_interpolation import memory_budget
    m = math.comb(n+d, d)
    if len(Xq) != m or len(Wq) != m or not Wq or min(Wq) <= 0:
        return None
    if any(len(x) != d for x in Xq) or len(set(map(tuple, Xq))) != m:
        return None
    budget = memory_budget()
    # Midpoint/radius, LAPACK inverse and copies, plus streamed Arb columns.
    if budget is not None and 8*(6*m*m+10*m*min(m,COLUMN_BLOCK))+192*3*m*min(m,COLUMN_BLOCK) > budget:
        return None
    ex = [e for e in itertools.product(range(n+1), repeat=d) if sum(e)<=n]
    assert len(ex)==m and not any(ex[0])
    def exact(x):
        q=Fraction(x)
        return arb(fmpq(q.numerator,q.denominator))
    def enclosure(values):
        # Enclose binary64 conversion of each exact Arb endpoint.
        lo=np.nextafter(np.fromiter((float(v.lower()) for v in values),float,count=len(values)),-np.inf)
        hi=np.nextafter(np.fromiter((float(v.upper()) for v in values),float,count=len(values)),np.inf)
        return V.to_midrad(lo,hi)
    with ctx.workprec(160):
        volume = arb.pi() ** (arb(d)/2)
        roots = [arb(k).sqrt() for k in range(n+2)]
        weights = [exact(v) for v in Wq]
        factors=[]
        for p,w in zip(Xq,weights):
            hs=[]
            for i,zq in enumerate(p):
                z=exact(zq)
                vals=[arb(1)]
                if n:
                    vals.append(z*roots[2])
                for k in range(1,n):
                    vals.append(z*roots[2]/roots[k+1]*vals[k]-roots[k]/roots[k+1]*vals[k-1])
                # Multiplication by the stored positive weight only once.
                hs.append([v*w for v in vals] if i==0 else vals)
            factors.append(hs)
        A=np.empty((m,m)); Ar=np.empty_like(A)
        F=arb_mat(m,1);F[0,0]=-volume
        for start in range(0,m,COLUMN_BLOCK):
            end=min(m,start+COLUMN_BLOCK);width=end-start
            # Column-major generation, transpose to a contiguous dense block.
            entries=[]
            for hs in factors[start:end]:
                # Cache partial products for repeated exponents on the first axes.
                first={(a,b):hs[0][a]*hs[1][b] for a in range(n+1) for b in range(n+1-a)} if d>=2 else None
                for e in ex:
                    a=first[e[0],e[1]] if d>=2 else hs[0][e[0]]
                    for i in range(2,d):a=a*hs[i][e[i]]
                    entries.append(a)
            B=arb_mat(width,m,entries).transpose()
            F=F+B*arb_mat(width,1,[1]*width)
            mid,rad=enclosure(entries)
            A[:,start:end]=mid.reshape(width,m).T
            Ar[:,start:end]=rad.reshape(width,m).T
            del entries,B,mid,rad
        if not (np.isfinite(A).all() and np.isfinite(Ar).all()):return None
        try:C=inv(A,overwrite_a=False,check_finite=False)
        except (ValueError,np.linalg.LinAlgError):return None
        if not np.isfinite(C).all():return None
        fm,fr=enclosure(F.entries())
        stepm,stepr=V.mm_iv(fm.reshape(1,m),fr.reshape(1,m),C.T)
        step=V.up(V.up(np.abs(stepm.ravel()))+stepr.ravel())
        sums=np.zeros(m)
        for start in range(0,m,COLUMN_BLOCK):
            end=min(m,start+COLUMN_BLOCK);width=end-start
            P,R=V.mm_iv(A[:,start:end].T,Ar[:,start:end].T,C.T)
            P=-P.T;R=R.T
            P[np.arange(start,end),np.arange(width)]+=1.
            terms=V.up(V.up(np.abs(P))+R)
            sums=V.up(sums+V.up(terms.sum(axis=1)*(1+V.gamma(width+2))+width*V.TINY))
        contraction=float(np.max(sums));correction=float(np.max(step))
        if not math.isfinite(contraction) or not math.isfinite(correction) or contraction>=1:return None
        radius=(arb(correction)/(1-arb(contraction))).upper()
        if not radius<1:return None
        # All weights remain strictly positive, and nodes are exact and fixed.
        distance=(exact(max(Wq))*radius).upper()
        if not distance<arb('1e-9'):return None
        return dict(proved=True,mode=MODE,inside=True,outside=False,
                    dist=float(np.nextafter(float(distance),np.inf)),equations=m,unknowns=m,
                    pos=True,neg=False,weights_proved='P',quality_proved='PI',
                    contraction_bound=contraction,relative_weight_bound=float(np.nextafter(float(radius),np.inf)))
