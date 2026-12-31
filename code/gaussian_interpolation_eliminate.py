"""Positive Gaussian interpolation by support reduction of rotated Hermite products."""
import argparse
from pathlib import Path
import time,sys
from math import comb,ceil
import numpy as np
from scipy.linalg import qr, solve
from scipy.special import roots_hermite
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import add_interpolation as interp
import build_atlas as atlas
from rule_io import write_rule

def pool(d, n, seed):
    rng=np.random.default_rng(seed)
    t,w=roots_hermite((n+2)//2)
    grid=np.stack(np.meshgrid(*([t]*d),indexing='ij'),axis=-1).reshape(-1,d)
    wg=np.prod(np.stack(np.meshgrid(*([w]*d),indexing='ij'),axis=-1),axis=-1).ravel()/np.pi**(d/2)
    x=[]; mass=[]
    copies=max(2,ceil(1.6*comb(n+d,d)/len(grid)))
    for i in range(copies):
        Q,_=np.linalg.qr(rng.normal(size=(d,d)))
        x.append(grid@Q); mass.append(wg/copies)
    x,m=np.concatenate(x),np.concatenate(mass)
    x,inv=np.unique(x,axis=0,return_inverse=True)
    return x,np.bincount(inv,weights=m),rng

def reduce(A,m,rng):
    M,N=A.shape
    scale=np.maximum(1,np.max(np.abs(A),axis=0))
    V=A/scale
    _,R,piv=qr(V,pivoting=True,mode='economic')
    if R.shape[1]<M or abs(R[M-1,M-1])<1e-14:
        return None
    ids=piv[:M].copy()
    rest=piv[M:].copy()
    rng.shuffle(rest)
    # Work in scaled column coordinates. T represents every remaining extra
    # column in the current square basis; pivot updates preserve this identity.
    b=m[ids]*scale[ids]
    c=m[rest]*scale[rest]
    T=solve(V[:,ids],V[:,rest])
    for j in range(len(rest)):
        v=T[:,j].copy()
        # Decrease the extra mass until zero or the first basic mass hits 0.
        ratios=np.divide(b,-v,out=np.full(M,np.inf),where=v < -1e-15)
        k=int(np.argmin(ratios))
        step=min(c[j],ratios[k])
        if step < -1e-10:
            return None
        b+=step*v
        if step==c[j]:
            continue
        b[k]=c[j]-step
        ids[k]=rest[j]
        if j+1<len(rest):
            z=T[k,j+1:].copy()/v[k]
            T[:,j+1:]-=v[:,None]*z[None,:]
            T[k,j+1:]=z
    return ids

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain',choices=('plane_gauss','space_gauss','hyperspace_gauss'),required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tries',type=int,default=4)
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if min(a.degree,a.tries,a.seconds)<=0:
        p.error('positive degree, tries and seconds required')
    M=interp.space_dimension(a.domain,a.degree)
    d=atlas.DIM[a.domain]
    order=(a.degree+2)//2
    count=max(2,ceil(1.6*M/order**d))*order**d
    budget=interp.memory_budget()
    if budget is not None and 8*(5*count*M+4*M*M)>budget:
        print('Gaussian interpolation exceeds available workspace',flush=True)
        return
    deadline=time.monotonic()+a.seconds
    best=None
    for j in range(a.tries):
        if time.monotonic()>deadline: break
        X,m,rng=pool(d,a.degree,a.seed+j)
        A=interp.hermite_basis(a.domain,a.degree,X).T
        rhs=np.zeros(M);rhs[0]=A[0,0]
        if len(X)<=M: continue
        try:
            ids=reduce(A,m,rng)
            if ids is None:
                continue
            B=A[:,ids]
            w=np.linalg.solve(B,rhs)*atlas.VOL[a.domain]
        except np.linalg.LinAlgError:
            continue
        print('try',j,'minw',min(w),'norm',np.max(np.abs(B@w/atlas.VOL[a.domain]-rhs)),flush=True)
        if not np.isfinite(w).all() or min(w)<=0: continue
        x=X[ids]
        error=atlas.moment_residual(a.domain,a.degree,x,w)
        info=interp.interpolation_metrics(a.domain,x,interp.memory_budget())
        print('stock',error,'info',info,flush=True)
        if info['degree']!=a.degree or error>atlas.RES_TOL: continue
        if best is None or info['condition']<best[0]: best=info['condition'],x,w
    if best is None: return
    cond,x,w=best
    rid=f'CA-{atlas.SYM[a.domain]}-{a.degree:02d}-{len(w)}-PI-INTP'
    r=dict(id=rid,family='interpolation',domain=a.domain,dimension=d,degree=a.degree,points=len(w),quality='PI',status='proposed',origin='found',author='Cubature Atlas numerical search',method='Positive support reduction from randomly rotated exact Gauss–Hermite product measures using QR basis selection and successive simplex pivots followed by square Hermite solve.',reproduce=dict(script='code/gaussian_interpolation_eliminate.py',seed=a.seed,command=f'python code/gaussian_interpolation_eliminate.py --domain {a.domain} --degree {a.degree} --seed {a.seed} --tries {a.tries} --seconds {a.seconds} --out results'),interpolation=dict(degree=a.degree,condition=cond),nodes=x.tolist(),weights=w.tolist())
    a.out.mkdir(parents=True,exist_ok=True)
    write_rule(a.out/(rid+'.json'),r)
    print(rid,cond,flush=True)
if __name__=='__main__':main()
