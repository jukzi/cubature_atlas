"""Equal-weight [-1,1] rules with ordered positive gaps and analytic Legendre moments.

Use odd exact degrees (reflection provides the adjacent odd moment for free).
A Christoffel lower bound from the outer Gauss node estimates minimum N.
All weights are exactly 2/N; the fit uses the full set of even Legendre moments.
"""
import argparse
import math
import sys

import numpy as np
from scipy.special import roots_legendre
from scipy.linalg import cho_factor, cho_solve

from equal_weights_search import rule_dict, write_rule_file


def lower_bound(degree):
    # For q=2m+1 a positive rule needs x_max >= the largest root of P_{m+1}.
    # The Christoffel bound on the weight of each outermost node gives N >= 2/w.
    _, w = roots_legendre((degree + 1)//2)
    return math.ceil(2/w[0] - 1e-10)


def moments(y, degree, centre):
    """Even Legendre moments and derivatives, normalized by volume."""
    m = degree//2
    n = 2*len(y)+centre
    p0, p1 = np.ones_like(y), y.copy()
    d0, d1 = np.zeros_like(y), np.ones_like(y)
    r = np.empty(m)
    jac = np.empty((m,len(y)))
    pc0, pc1 = 1., 0.
    k = 0
    for j in range(1,2*m):
        p = ((2*j+1)*y*p1-j*p0)/(j+1)
        d = ((2*j+1)*(p1+y*d1)-j*d0)/(j+1)
        pc = -j*pc0/(j+1)
        if (j+1)%2==0:
            r[k]=(2*p.sum()+centre*pc)/n
            jac[k]=2*d/n
            k+=1
        p0,p1=p1,p
        d0,d1=d1,d
        pc0,pc1=pc1,pc
    return r,jac


def gap_fit(degree,n,seed,steps=250,start=None,min_gap=2e-6):
    k,centre=divmod(n,2)
    if k<degree//2:
        return None,9.
    rng=np.random.default_rng(seed)
    if start is None:
        # Exact midpoint grid, jitter on the spacing scale, not a fixed 0.02.
        y=(2*np.arange(k)+1+centre)/n
        y=np.sort(np.clip(y+rng.normal(0,.15/n,k),min_gap,1-min_gap))
    else:
        y=np.array(start,copy=True)
    total=1-(k+1)*min_gap
    if total<=0:
        return None,9.
    gaps=np.diff(np.r_[0,y,1])
    prob=np.maximum(gaps-min_gap,1e-12)
    z=np.log(prob)
    def decode(z):
        exp=np.exp(z-z.max())
        p=exp/exp.sum()
        g=min_gap+total*p
        return np.cumsum(g)[:-1],p
    lam=1e-5
    best=9.
    stagnant=0
    for it in range(steps):
        y,p=decode(z)
        r,j=moments(y,degree,centre)
        err=float(np.max(abs(r)))
        norm=float(r@r)
        if err<2e-15:
            return y,err
        if err<best*.995:
            best=err
            stagnant=0
        else:
            stagnant+=1
        if stagnant>35:
            break
        cumulative=np.c_[np.cumsum(j[:,::-1],axis=1)[:,::-1],np.zeros(len(r))]
        weighted=cumulative*p
        J=total*(weighted-(weighted.sum(axis=1))[:,None]*p)
        # Row-scale only the step, never the numerical acceptance criterion.
        scale=np.maximum(np.linalg.norm(J,axis=1),1e-12)
        A=J/scale[:,None]
        rhs=r/scale
        H=A@A.T
        diag=np.diag_indices_from(H)
        accepted=False
        for tr in range(9):
            h=H.copy()
            h[diag]+=lam
            dz=-A.T@cho_solve(cho_factor(h,check_finite=False),rhs,check_finite=False)
            dz=np.clip(dz,-4,4)
            zz=z+dz
            yy,_=decode(zz)
            rr,_=moments(yy,degree,centre)
            if np.all(np.isfinite(rr)) and rr@rr<norm:
                z=zz
                lam=max(lam*.3,1e-13)
                accepted=True
                break
            lam*=5
        if not accepted:
            break
    y,_=decode(z)
    r,_=moments(y,degree,centre)
    return (y if max(abs(r))<1e-14 else None),float(max(abs(r)))


def resize(y,n,old_n):
    """Interpolate quantiles/deletion warm start into a new symmetric point count."""
    k=n//2
    old=np.r_[-y[::-1], ([0.] if old_n%2 else []), y]
    full=np.interp((np.arange(n)+.5)/n,(np.arange(old_n)+.5)/old_n,old)
    return full[-k:] if k else np.empty(0)


def solve_degree(degree,seed,steps=250,margin=2e-6,max_factor=1.25):
    lo=lower_bound(degree)
    # Start modestly above bound, then bisect downward and attempt lower counts.
    hi=max(lo,math.ceil(lo*1.10))
    best=None
    log=[]
    rng=np.random.default_rng(seed)
    def try_n(n,warm=None,old_n=None,tries=3):
        for i in range(tries):
            start=resize(warm,n,old_n) if i==0 and warm is not None else None
            if i==1 and warm is not None:
                start=np.sort(np.clip(resize(warm,n,old_n)+rng.normal(0,.08/n,n//2),margin,1-margin))
            y,e=gap_fit(degree,n,int(rng.integers(2**31)),steps,start,margin)
            log.append((n,e))
            if y is not None:
                return y
        return None
    while hi<=math.ceil(lo*max_factor)+3:
        y=try_n(hi,tries=3)
        if y is not None:
            best=(hi,y)
            break
        hi+=max(1,math.ceil(lo*.025))
    if best is None:
        return None,log
    low=lo
    while low<best[0]:
        n=(low+best[0])//2
        y=try_n(n,best[1],best[0],tries=3)
        if y is not None:
            best=(n,y)
        else:
            low=n+1
    # Retry a genuine count reduction from the best warm result. A successful
    # jump is followed by another; near the limit test both parities.
    stride=max(1,(best[0]-lo)//4)
    while stride>=1 and best[0]>lo:
        n=max(lo,best[0]-stride)
        y=try_n(n,best[1],best[0],tries=3)
        if y is not None:
            best=(n,y)
        else:
            if stride==1:
                if n-1>=lo:
                    y=try_n(n-1,best[1],best[0],tries=3)
                    if y is not None:
                        best=(n-1,y)
                        continue
                break
            stride=max(1,stride//2)
    return best,log


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--seed",type=int,default=71)
    parser.add_argument("--steps",type=int,default=250)
    parser.add_argument("--min-gap",type=float,default=2e-6)
    parser.add_argument("--max-factor",type=float,default=1.25)
    parser.add_argument("--out",required=True)
    a=parser.parse_args()
    if a.degree<3 or a.degree%2!=1:
        parser.error("use an odd degree >=3")
    result,log=solve_degree(a.degree,a.seed,a.steps,a.min_gap,a.max_factor)
    print("trials",a.degree,log,flush=True)
    if result is None:
        return 1
    n,y=result
    x=np.r_[-y[::-1],([0.] if n%2 else []),y]
    check=np.diff(np.r_[-1,x,1])
    r,_=moments(y,a.degree,n%2)
    if min(check)<a.min_gap*.99 or max(abs(r))>=1e-14:
        raise RuntimeError("invalid fit")
    record=rule_dict("interval",a.degree,x[:,None],
        "python code/interval_equal_gap.py --degree %d --seed %d --steps %d --min-gap %.12g --max-factor %.12g --out rules/literature/1d/equal_weights_1874/interval"%(a.degree,a.seed,a.steps,a.min_gap,a.max_factor),a.seed,
        "Reflection-symmetric equal weights, analytic even Legendre moments, ordered positive normalized gaps with a fixed minimum separation; row-scaled damped Newton and actual lower-count trials.")
    record.update(author="OpenAI (AI-assisted)",status="proposed",symmetry="full",residual_reported=float(max(abs(r))))
    record["reproduce"]["script"]="code/interval_equal_gap.py"
    print("SUCCESS",a.degree,n,"bound",lower_bound(a.degree),"res",max(abs(r)),"gap",min(check),write_rule_file(record,a.out),flush=True)
    return 0


if __name__=="__main__":
    sys.exit(main())
