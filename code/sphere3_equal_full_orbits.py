"""Degree-nine equal-weight B4 designs on the unit 3-sphere.

Signed permutations reduce the moment equations to symmetric polynomials of
degree <= 4 in squared coordinates. Since e1 = 1 on the sphere, it suffices to
match e2, e3, e4 and e2**2 (the elementary symmetric polynomials).
"""
import argparse
import itertools as it
import json
import math
from pathlib import Path
import time
from fractions import Fraction

import numpy as np
from scipy.optimize import least_squares

# Fixed orbit sizes followed by 1-dimensional orbit types.
SIZES = (8, 24, 32, 16, 48, 96, 64, 96)
FIXED = [(1., 0, 0, 0), (.5, .5, 0, 0), (1/3, 1/3, 1/3, 0), (.25,)*4]
LIMITS = [(1e-7, .5-1e-7), (1e-7, .5-1e-7), (1e-7, 1/3-1e-7), (1e-7, .25-1e-7)]

def moment(exponents):
    s = sum(exponents)
    return Fraction(math.prod(math.prod(range(1,2*k,2)) for k in exponents),
                    math.prod(range(4,4+2*s,2)))

def targets():
    ps = list(it.combinations(range(4),2))
    ts = list(it.combinations(range(4),3))
    def ev(seq):
        return moment([sum(i in t for t in seq) for i in range(4)])
    return np.array([sum(ev([i]) for i in ps),sum(ev([i]) for i in ts),
                     ev([tuple(range(4))]),sum(ev([a,b]) for a in ps for b in ps)],float)

TARGET = targets()

def generator(kind,t):
    if kind == 4:
        return (t,1-t,0,0)
    if kind == 5:
        return (t,t,1-2*t,0)
    if kind == 6:
        return (t,t,t,1-3*t)
    return (t,t,.5-t,.5-t)

def invariants(x):
    e2=sum(x[i]*x[j] for i,j in it.combinations(range(4),2))
    return np.array([e2,sum(x[i]*x[j]*x[k] for i,j,k in it.combinations(range(4),3)),math.prod(x),e2*e2])

def layouts(max_nodes):
    for fixed in it.product(range(2),repeat=4):
        for variable in it.product(range(6),repeat=4):
            n=sum(s*k for s,k in zip(SIZES,fixed+variable))
            if n>max_nodes or n<80 or sum(variable)<3 or sum(variable)>6:
                continue
            if fixed[3]+variable[2]+variable[3] < 1:
                continue
            kinds=[k for k,m in enumerate(variable,4) for _ in range(m)]
            yield n,fixed,kinds

def expand(g):
    return np.array([np.sqrt(v)*signs for v in set(it.permutations(g))
                     for signs in it.product(*[(-1,1) if z else (1,) for z in v])])

def search(max_nodes, seed, seconds):
    rng=np.random.default_rng(seed)
    end=time.monotonic()+seconds
    best=float('inf')
    nfit=0
    for n,fixed,ks in sorted(layouts(max_nodes),key=lambda x:(x[0],x[1],x[2])):
        constants=sum((SIZES[i]*invariants(FIXED[i]) for i in range(4) if fixed[i]),np.zeros(4))
        lo,hi=np.array([LIMITS[k-4] for k in ks]).T
        def residual(par):
            return ((constants+sum((SIZES[k]*invariants(generator(k,t)) for k,t in zip(ks,par)),np.zeros(4)))/n-TARGET)/TARGET
        for _ in range(10):
            if time.monotonic()>end:
                print('budget expired, fits',nfit,'best',best,flush=True)
                return
            fit=least_squares(residual,rng.uniform(lo,hi),bounds=(lo,hi),max_nfev=350,ftol=1e-12,xtol=1e-12,gtol=1e-12)
            nfit+=1
            err=np.linalg.norm(residual(fit.x),np.inf)
            if err<best:
                best=err
                print('best',n,fixed,ks,err,flush=True)
            if err>1e-12:
                continue
            gs=[FIXED[i] for i in range(4) if fixed[i]]+[generator(k,t) for k,t in zip(ks,fit.x)]
            X=np.vstack([expand(g) for g in gs])
            if len(X)!=n or len(np.unique(np.round(X,9),axis=0))!=n:
                continue
            print('valid',n,fixed,ks,fit.x,err,'fits',nfit,flush=True)
            return X,n,fixed,ks,fit.x,err
    print('exhausted, fits',nfit,'best',best,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--max-points',type=int,default=320)
    ap.add_argument('--seed',type=int,default=8509)
    ap.add_argument('--seconds',type=int,default=120)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    res=search(args.max_points,args.seed,args.seconds)
    if res is None:
        return
    X,n,fixed,ks,ts,err=res
    uid=f'CA-S3-09-{n}-PI-SEQW'
    script='code/sphere3_equal_full_orbits.py'
    r=dict(id=uid,family='symmetric_equal_weights',domain='sphere3',dimension=4,degree=9,points=n,quality='PI',symmetry='full',status='proposed',origin='found',author='OpenAI',method='B4 signed-permutation orbit enumeration and bounded least squares of four normalized invariant moments of squared coordinates; equal per-node weights.',reproduce=dict(script=script,seed=args.seed,command=f'python {script} --max-points {args.max_points} --seed {args.seed} --seconds {args.seconds} --out results'))
    r['nodes']=np.column_stack([X,np.full(n,2*math.pi**2/n)]).tolist()
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/(uid+'.json')).write_text(json.dumps(r,indent=1)+'\n')

if __name__=='__main__':
    main()
