"""Positive unisolvent prism and pyramid cubature by exact product support reduction."""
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

def product(domain, m, offset):
    if domain == 'prism':
        # The Duffy map x=(1-y)u has Jacobian 1-y.
        u, wu = roots_jacobi(m, 0, 0)
        y, wy = roots_jacobi(m+offset, 1, 0)
        z, wz = roots_jacobi(m, 0, 0)
        U,Y,Z = np.meshgrid((u+1)/2, (y+1)/2, z, indexing='ij')
        X = np.stack([(1-Y)*U, Y, Z], axis=-1).reshape(-1,3)
    else:
        u, wu = roots_jacobi(m,0,0)
        y, wy = roots_jacobi(m+offset,0,0)
        z, wz = roots_jacobi(m,2,0)
        U,Y,Z = np.meshgrid(u,y,(z+1)/2,indexing='ij')
        X=np.stack([(1-Z)*U,(1-Z)*Y,Z],axis=-1).reshape(-1,3)
    w=(wu[:,None,None]*wy[None,:,None]*wz[None,None,:]).ravel()
    return X,w/w.sum()

def pool(domain,n):
    m=(n+2)//2
    x=[]
    w=[]
    for j in range(3):
        X,W=product(domain,m+j,1 if j==2 else 0)
        if domain=='prism':
            bary=np.c_[X[:,:2],1-X[:,:2].sum(axis=1)]
            X[:,:2]=bary[:,[(j+0)%3,(j+1)%3]]
        if domain=='pyramid' and j==2:
            X=X[:,[1,0,2]]
        x.append(X)
        w.append(W/3)
    X,idx=np.unique(np.concatenate(x),axis=0,return_inverse=True)
    return X,np.bincount(idx,weights=np.concatenate(w))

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
    p.add_argument('--domain',choices=('prism','pyramid'),required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tries',type=int,default=4)
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if min(a.degree,a.tries,a.seconds)<=0:
        p.error('positive degree, tries and seconds required')
    M=interp.space_dimension(a.domain,a.degree)
    vol=atlas.VOL[a.domain]
    deadline=time.monotonic()+a.seconds
    rng=np.random.default_rng(a.seed)
    X,m=pool(a.domain,a.degree)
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
        if info['degree']!=a.degree or error>atlas.RES_TOL or atlas.margin(a.domain,x)<0:
            continue
        if best is not None and info['condition']>=best:
            continue
        best=info['condition']
        rid=f'CA-{atlas.SYM[a.domain]}-{a.degree:02d}-{len(w)}-PI-INTP'
        r=dict(id=rid,family='interpolation',domain=a.domain,dimension=3,degree=a.degree,points=len(w),quality='PI',status='proposed',origin='found',author='Cubature Atlas numerical search',method='Positive support reduction from three exact Duffy Gauss-Jacobi product measures, using QR basis selection and successive simplex pivots followed by a square orthogonal polynomial solve.',reproduce=dict(script='code/volume_interpolation_eliminate.py',seed=a.seed,command=f'python code/volume_interpolation_eliminate.py --domain {a.domain} --degree {a.degree} --seed {a.seed} --tries {a.tries} --seconds {a.seconds} --out results'),interpolation=dict(degree=a.degree,condition=best),nodes=x.tolist(),weights=w.tolist())
        a.out.mkdir(parents=True,exist_ok=True)
        write_rule(a.out/(rid+'.json'),r)
        print(rid,best,flush=True)
if __name__=='__main__':
    main()
