"""Compact fully symmetric cubature on the shell 1/2 <= |x| <= 1.

Enumerate axis, edge-diagonal and body-diagonal radius orbits and fit
independent even permutation-invariant moments of the normalized volume
measure. Try smaller orbit allocations before increasing the point count.
"""
import argparse
from itertools import permutations, product, combinations_with_replacement
from math import sqrt, pi
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

R=.5
V=4*pi/3*(1-R**3)
SHAPE={"a":(1,0,0), "e":(.5,.5,0), "c":(1/3,1/3,1/3)}
ORBIT_SIZE={"a":6,"e":12,"c":8}


def df(k):
    r=1
    while k>1:
        r*=k
        k-=2
    return r


def moment(a):
    k=2*sum(a)
    return 3*np.prod([df(2*i-1) for i in a])/((k+3)*df(k+1))*(1-R**(k+3))/(1-R**3)


def fit(q,types,rng,tries=16):
    ex=np.array([p for p in product(range(q//2+1),repeat=3)
                 if sum(p)<=q//2 and p[0]>=p[1]>=p[2]])
    tgt=np.array([moment(a) for a in ex])
    k=ex.sum(1)
    B=np.stack([np.mean(np.prod(np.array(sorted(set(permutations(SHAPE[t]))))[None,:,:]
                               **ex[:,None,:],axis=2),axis=1) for t in types],axis=1)
    N=len(types)

    def residual(v):
        x=v[:N]
        m=v[N:]
        return np.sum(B*x[None,:]**k[:,None]*m[None,:],axis=1)/tgt-1

    def jacobian(v):
        x=v[:N]
        m=v[N:]
        C=B*x[None,:]**k[:,None]/tgt[:,None]
        return np.concatenate([C*k[:,None]*m[None,:]/x[None,:],C],axis=1)

    best=None
    for _ in range(tries):
        x=rng.uniform(.251,.999,N)
        m=rng.dirichlet(np.ones(N))
        result=least_squares(residual,np.r_[x,m],jac=jacobian,
                             bounds=(np.r_[[.25000000001]*N,[1e-8]*N],np.r_[[.99999999999]*N,[1.]*N]),
                             max_nfev=700,ftol=1e-14,gtol=1e-14,xtol=1e-14)
        v=result.x.copy()
        for _ in range(6):
            step=np.linalg.lstsq(jacobian(v),-residual(v),rcond=None)[0]
            trial=v+step
            if (np.any(trial[:N]<=.25) or np.any(trial[:N]>=1) or np.any(trial[N:]<=0)
                    or np.linalg.norm(residual(trial))>np.linalg.norm(residual(v))):
                break
            v=trial
        err=max(abs(residual(v)))
        margins=min(min(v[:N]-.25),min(1-v[:N]),min(v[N:]))
        score=(err>1e-11,-margins if err<=1e-11 else err)
        if best is None or score<best[0]:
            best=(score,v,err,margins)
    return best


def expand(types, params):
    N=len(types)
    nodes=[]
    for t,r,m in zip(types,params[:N],params[N:]):
        p=np.sqrt(np.array(SHAPE[t])*r)
        orbit=sorted(set(tuple(float(s*b) for s,b in zip(sign,x))
                         for x in set(permutations(p)) for sign in product([-1,1],repeat=3)))
        assert len(orbit)==ORBIT_SIZE[t]
        nodes += [list(x)+[float(m*V/len(orbit))] for x in orbit]
    return nodes


def search(q,seed=None,tries=16,max_points=None):
    if q==3:
        # Exact spherical second moment; an octahedron is a 3-design.
        r=sqrt(3/5*(1-R**5)/(1-R**3))
        pts=sorted(set(permutations((r,0.,0.)))|set(permutations((-r,0.,0.))))
        return [list(p)+[V/6] for p in pts]
    if q not in (5,7):
        raise ValueError("supported degrees are 3, 5 and 7")
    rng=np.random.default_rng(42+q if seed is None else seed)
    cap=max_points if max_points is not None else {5:14,7:32}[q]
    cands=[]
    for k in range(1,cap//6+1):
        for types in combinations_with_replacement("aec",k):
            if q>=5 and not ("c" in types or "e" in types):
                continue
            if q>=7 and ("c" not in types or "e" not in types):
                continue
            count=sum(ORBIT_SIZE[t] for t in types)
            if count<=cap:
                cands.append((count,types))
    for count,types in sorted(cands):
        sol=fit(q,types,rng,tries)
        print("degree",q,"count",count,"orbits",types,"residual",sol[2],flush=True)
        if sol[2]<1e-11 and sol[3]>1e-7:
            return expand(types,sol[1])
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree",type=int,required=True,choices=(3,5,7))
    parser.add_argument("--seed",type=int)
    parser.add_argument("--tries",type=int,default=16)
    parser.add_argument("--max-points",type=int)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    nodes=search(args.degree,args.seed,args.tries,args.max_points)
    if nodes is None or (args.max_points is not None and len(nodes)>args.max_points):
        raise SystemExit("no valid compact candidate")
    args.out.write_text(json.dumps(nodes),encoding="utf-8")


if __name__=="__main__":
    main()
