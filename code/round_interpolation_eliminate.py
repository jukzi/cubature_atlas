"""Positive unisolvent round-domain cubature by exact product support reduction."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
from scipy.linalg import qr, solve
from scipy.linalg.blas import dger
from scipy.special import roots_jacobi, roots_legendre
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import add_interpolation as interp
import build_atlas as atlas
from rule_io import write_rule

def product(domain,n,j):
    # More than n azimuthal points annihilate every nonconstant Fourier
    # mode through degree n.  The remaining terms are polynomials in the
    # polar height or squared radius.  Each translated/angularly staggered
    # product is exact separately; their positive average enlarges the
    # support enough for an unisolvent subset.
    m=(n+2)//2+j
    phi=2*np.pi*(np.arange(n+1+j)+.37*j)/(n+1+j)
    if domain=='torus':
        # The surface measure contributes one additional meridional
        # Fourier order through the Jacobian 2+cos(v).
        v=2*np.pi*(np.arange(n+2+j)+.29*j)/(n+2+j)
        U,V=np.meshgrid(phi,v)
        rho=2+np.cos(V)
        X=np.c_[(rho*np.cos(U)).ravel(),(rho*np.sin(U)).ravel(),np.sin(V).ravel()]
        w=rho.ravel()
    elif domain=='shell':
        # The r^2 Jacobian raises the radial degree by two.
        t,tw=roots_legendre(m)
        r,rw=roots_legendre(m+1)
        r=(3+r)/4
        R,T,P=np.meshgrid(r,t,phi,indexing='ij')
        X=np.stack([R*np.sqrt(1-T*T)*np.cos(P),R*np.sqrt(1-T*T)*np.sin(P),R*T],axis=-1).reshape(-1,3)
        w=np.broadcast_to((rw*r*r)[:,None,None]*tw[None,:,None],R.shape).ravel()
    else:
        # Use squared disk radius as the uniform radial variable and the
        # z^2 cross-sectional area factor for the cone height.
        t,tw=roots_legendre((n+4)//4+j)
        r=np.sqrt((t+1)/2)
        if domain=='cone':
            z,zw=roots_jacobi(m,0,2)
            z=(z+1)/2
        else:
            z,zw=roots_legendre(m)
        Z,R,P=np.meshgrid(z,r,phi,indexing='ij')
        Q=R*Z if domain=='cone' else R
        X=np.stack([Q*np.cos(P),Q*np.sin(P),Z],axis=-1).reshape(-1,3)
        w=np.broadcast_to(zw[:,None,None]*tw[None,:,None],Z.shape).ravel()
    return X,w/w.sum()

def pool(domain,n,phase_step=1):
    x=[]
    w=[]
    for j in range(2):
        X,W=product(domain,n,j*phase_step)
        x.append(X)
        w.append(W/2)
    X,idx=np.unique(np.concatenate(x),axis=0,return_inverse=True)
    return X,np.bincount(idx,weights=np.concatenate(w))

def reduce(A,m,rng,blas_pivots=False):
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
    if blas_pivots:
        T=np.asfortranarray(T)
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
            if blas_pivots:
                T[:,j+1:]=dger(-1.0,v,z,a=T[:,j+1:],overwrite_a=1)
            else:
                T[:,j+1:]-=v[:,None]*z[None,:]
            T[k,j+1:]=z
    return ids

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain',choices=('cone','cylinder','shell','torus'),required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--phase-step',type=int,default=1)
    p.add_argument('--blas-pivots',action='store_true')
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
    X,m=pool(a.domain,a.degree,a.phase_step)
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
            ids=reduce(A,m,rng,a.blas_pivots)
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
        if info['degree']!=a.degree or error>atlas.RES_TOL or (a.domain!='torus' and atlas.margin(a.domain,x)<0):
            continue
        if best is not None and info['condition']>=best:
            continue
        best=info['condition']
        rid=f'CA-{atlas.SYM[a.domain]}-{a.degree:02d}-{len(w)}-PI-INTP'
        r=dict(id=rid,family='interpolation',domain=a.domain,dimension=3,degree=a.degree,points=len(w),quality='PI',status='proposed',origin='found',author='Cubature Atlas numerical search',method='Positive support reduction from two exact polar product measures with staggered angles, using QR basis selection and successive simplex pivots followed by a square orthogonal polynomial solve.',reproduce=dict(script='code/round_interpolation_eliminate.py',seed=a.seed,command=f'python code/round_interpolation_eliminate.py --domain {a.domain} --degree {a.degree} --seed {a.seed} --tries {a.tries} --seconds {a.seconds} --phase-step {a.phase_step}'+(' --blas-pivots' if a.blas_pivots else '')+' --out results'),interpolation=dict(degree=a.degree,condition=best),nodes=x.tolist(),weights=w.tolist())
        a.out.mkdir(parents=True,exist_ok=True)
        write_rule(a.out/(rid+'.json'),r)
        print(rid,best,flush=True)
if __name__=='__main__':
    main()
