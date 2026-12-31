"""Positive unisolvent round domains cubature by exact product support reduction."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
from scipy.linalg import qr, solve
from scipy.special import roots_jacobi
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import add_interpolation as interp
import build_atlas as atlas
from rule_io import write_rule

def product(domain,n,j,rng):
    d=atlas.DIM[domain]
    k=n+1+j
    phi=2*np.pi*(np.arange(k)+0.137*j)/k
    if d==2:
        X=np.c_[np.cos(phi),np.sin(phi)]
        w=np.ones(k)/k
    elif d==3:
        t,v=roots_jacobi((n+2)//2+j,0,0)
        t,u=np.meshgrid(t,phi,indexing='ij')
        X=np.c_[(np.sqrt(1-t*t)*np.cos(u)).ravel(),(np.sqrt(1-t*t)*np.sin(u)).ravel(),t.ravel()]
        w=np.repeat(v,k)/(2*k)
    else:
        t,v=roots_jacobi((n+4)//4+j,0,0)
        t,u,z=np.meshgrid((t+1)/2,phi,phi+0.173*j,indexing='ij')
        X=np.c_[(np.sqrt(t)*np.cos(u)).ravel(),(np.sqrt(t)*np.sin(u)).ravel(),(np.sqrt(1-t)*np.cos(z)).ravel(),(np.sqrt(1-t)*np.sin(z)).ravel()]
        w=np.repeat(v,k*k)/(2*k*k)
    Q,_=np.linalg.qr(rng.normal(size=(d,d)))
    X=X@Q
    if domain not in interp.SURFACE:
        t,v=roots_jacobi((n+4)//4+j,0,d/2-1)
        X=np.concatenate([np.sqrt((t0+1)/2)*X for t0 in t])
        w=np.concatenate([v0*w for v0 in v/v.sum()])
    return X,w/w.sum()

def pool(domain,n,products=3):
    rng=np.random.default_rng(42)
    xp=[]
    wp=[]
    for j in range(products):
        X,W=product(domain,n,j,rng)
        xp.append(X)
        wp.append(W/products)
    X,idx=np.unique(np.concatenate(xp),axis=0,return_inverse=True)
    return X,np.bincount(idx,weights=np.concatenate(wp))

def reduce(A,m,rng):
    M,N=A.shape
    scale=np.maximum(1,np.max(np.abs(A),axis=0))
    V=A/scale
    _,R,piv=qr(V,pivoting=True,mode='economic')
    if min(R.shape)<M or abs(R[M-1,M-1])<1e-14:
        print('rank failure',flush=True)
        return None
    ids=piv[:M].copy()
    rest=piv[M:].copy()
    rng.shuffle(rest)
    # Work in scaled column coordinates. T expresses the extra columns
    # in the current square basis; simplex pivots preserve that relation.
    b=m[ids]*scale[ids]
    c=m[rest]*scale[rest]
    T=solve(V[:,ids],V[:,rest])
    for j in range(len(rest)):
        # Decrease the extra mass, pivoting when a basic mass reaches zero.
        v=T[:,j].copy()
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
    p.add_argument('--domain',choices=('disk','ball','sphere','hyperball','sphere3'),required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tries',type=int,default=4)
    p.add_argument('--products',type=int,choices=(2,3),default=3)
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if min(a.degree,a.tries,a.seconds)<=0:
        p.error('positive degree, tries and seconds required')
    M=interp.space_dimension(a.domain,a.degree)
    vol=atlas.VOL[a.domain]
    deadline=time.monotonic()+a.seconds
    rng=np.random.default_rng(a.seed)
    X,m=pool(a.domain,a.degree,a.products)
    print('nodes pool',len(X),'target',M,flush=True)
    budget=interp.memory_budget()
    if budget is not None and 8*(5*len(X)*M+4*M*M)>budget:
        print('exceeds workspace budget',flush=True)
        return
    A=interp.evaluation_matrix(a.domain,a.degree,X).T
    rhs=np.zeros(M)
    rhs[0]=A[0,0]
    print('pool error',np.max(np.abs(A@m-rhs)),flush=True)
    best=None
    for j in range(a.tries):
        if time.monotonic()>deadline:
            break
        try:
            ids=reduce(A,m,rng)
            if ids is None:
                continue
            B=A[:,ids]
            w=np.linalg.solve(B,rhs)*vol
        except np.linalg.LinAlgError:
            continue
        print('try',j,'minw',min(w),'norm',np.max(np.abs(B@w/vol-rhs)),flush=True)
        if not np.isfinite(w).all() or min(w)<=0:
            continue
        x=X[ids]
        error=atlas.moment_residual(a.domain,a.degree,x,w)
        info=interp.interpolation_metrics(a.domain,x,interp.memory_budget())
        print('stock',error,'info',info,flush=True)
        if info['degree']!=a.degree or error>atlas.RES_TOL or atlas.quality(float(min(w)),atlas.margin(a.domain,x))!="PI":
            continue
        if best is not None and info['condition']>=best:
            continue
        best=info['condition']
        rid=f'CA-{atlas.SYM[a.domain]}-{a.degree:02d}-{len(w)}-PI-INTP'
        r=dict(id=rid,family='interpolation',domain=a.domain,dimension=atlas.DIM[a.domain],degree=a.degree,points=len(w),quality='PI',status='proposed',origin='found',author='Cubature Atlas numerical search',method='Positive support reduction from rotated exact angular-radial Gauss-Jacobi product measures, using QR basis selection and successive simplex pivots followed by a square orthogonal polynomial solve.',reproduce=dict(script='code/round_interpolation_rank.py',seed=a.seed,command=f'python code/round_interpolation_rank.py --domain {a.domain} --degree {a.degree} --seed {a.seed} --tries {a.tries} --products {a.products} --seconds {a.seconds} --out results'),interpolation=dict(degree=a.degree,condition=best),nodes=x.tolist(),weights=w.tolist())
        a.out.mkdir(parents=True,exist_ok=True)
        write_rule(a.out/(rid+'.json'),r)
        print(rid,best,flush=True)
if __name__=='__main__':
    main()
