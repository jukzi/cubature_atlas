"""Conservative binary64 enclosure of stored S³ and B⁴ monomial residuals.

The exact fractions are never replaced as rule data. When the conservative
bound cannot prove the existing tolerance, callers use the original exact
integer implementation. This only accelerates the normalized stored check,
not the existence proof.

For each monomial term of degree <= n, rounded coordinate/weight conversion
accounts for at most n+1 factors (one per occurrence); repeated
multiplication to form powers accounts for at most n factors; multiplying
four powers and the weight accounts for four more. An explicitly
implemented binary reduction with zero padding adds exactly ceil(log2 N)
rounding factors on a path; it does not depend on NumPy's summation
implementation. With u=2^-52, this even bounds a directed IEEE rounding
instead of relying on round-to-nearest. The standard product bound is
gamma_K=K*u/(1-K*u), K=2n+ceil(log2 N)+8. Multiplying it by the exact global sum of
absolute monomial-term bounds encloses cancellation as well.

For underflow, even flush-to-zero is covered by an additive min-normal
error per operation. Inputs are restricted to magnitude <=2, degree <=128
and <=1e6 terms, so no overflow can occur. The deliberately loose additive
budget counts every operation on every term and bounds the propagation
through all multiplication factors by 3^(2n+20) and through rounding in
the reduction by 2. This is negligible at the admitted degrees and sizes.
"""
from fractions import Fraction as F
from functools import lru_cache
import math
import numpy as np


def exact_antipodal_representatives(Xq,Wq):
    """Only exploit exact opposite coordinates and identical exact weights."""
    data={tuple(p):w for p,w in zip(Xq,Wq)}
    if len(data)!=len(Xq) or len(Xq)%2:return None
    reps=[];weights=[]
    for p,w in data.items():
        neg=tuple(-v for v in p)
        if neg==p or neg not in data or data[neg]!=w:return None
        if p<neg:reps.append(p);weights.append(2*w)
    return reps,weights


def stored_bound(n,Xq,Wq,*,surface=True):
    """Return rigorous upper bound, or None when this path is inadmissible."""
    if not 0<=n<=128 or not 1<=len(Xq)<=1_000_000 or len(Xq)!=len(Wq):return None
    pair=exact_antipodal_representatives(Xq,Wq)
    antipodal=pair is not None
    if antipodal:Xq,Wq=pair
    N=len(Xq)
    A=max([F(1)]+[abs(v) for p in Xq for v in p])
    S=sum(map(abs,Wq),F(0))
    if A>2 or S>2:return None
    levels=(N-1).bit_length()
    u=F(1,2**52);K=2*n+levels+8
    if K*u>=F(1,2):return None
    gamma=K*u/(1-K*u)
    err=gamma*S*A**n+F(2*N*(2*n+2*N+40)*3**(2*n+20),2**1022)

    X=np.asarray(Xq,dtype=np.float64);W=np.asarray(Wq,dtype=np.float64)
    if X.shape!=(N,4) or not np.isfinite(X).all() or not np.isfinite(W).all():return None
    # Memory: 4(n+1) float arrays; bound the fast path explicitly.
    if 4*(n+1)*N>20_000_000:return None
    powers=np.ones((4,n+1,N),dtype=np.float64)
    for k in range(1,n+1):powers[:,k,:]=powers[:,k-1,:]*X.T

    @lru_cache(maxsize=None)
    def target(a):
        if any(v%2 for v in a):return F(0)
        # Uniform S³ or B⁴: odd double factorials over the radial
        # moment denominator 4*6*... or 6*8*..., respectively.
        start = 4 if surface else 6
        return F(math.prod(math.prod(range(1,v,2)) for v in a),
                 math.prod(range(start,start+sum(a),2)))

    # Explicit balanced addition tree. Padded entries stay zero because
    # every in-place output prefix is no longer than N.
    scratch=np.zeros(1<<levels,dtype=np.float64)
    def sum_terms(r,v):
        np.multiply(r,v,out=scratch[:N])
        m=len(scratch)
        while m>1:
            half=m//2
            # RHS creates a temporary array, so overlapping prefixes are safe.
            scratch[:half]=scratch[:m:2]+scratch[1:m:2]
            m=half
        return float(scratch[0])

    worst=F(0)
    for a in range(n+1):
        p=W*powers[0,a]
        for b in range(n-a+1):
            q=p*powers[1,b]
            for c in range(n-a-b+1):
                r=q*powers[2,c]
                # Odd-total-degree moments cancel exactly for verified pairs.
                start=(a+b+c)%2 if antipodal else 0
                step=2 if antipodal else 1
                for d in range(start,n-a-b-c+1,step):
                    got=sum_terms(r,powers[3,d])
                    if not math.isfinite(got):return None
                    exact=target(tuple(sorted((a,b,c,d))))
                    # Convert floating result to exact binary fraction before
                    # the subtraction, avoiding any further rounding.
                    value=abs(F(got)-exact)
                    if value>worst:worst=value
    return worst+err
