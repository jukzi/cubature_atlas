"""Equal-weight cylinder continuation from a lower-degree cyclic rule."""
import argparse
import math
import shlex
import sys
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.stats import qmc
from round_volume_warm import PolarSystem, compress, expand, verify, transforms
from rule_io import load_rule, dumps_rule


def system(degree, X, K, symmetry):
    n = int(K.sum())
    W = K/n
    S = PolarSystem(degree, X, W, K, symmetry, 1e-4)
    oldmask = S.mask.copy()
    S.mask[:,3] = False
    keep = S.mask[oldmask]
    S.lo, S.hi = S.lo[keep], S.hi[keep]
    S.p[:,3] = W
    coords=np.where(S.mask.ravel())[0]
    S.lo[coords%4==0]=.004
    S.p[S.mask]=np.clip(S.p[S.mask],S.lo+1e-9,S.hi-1e-9)
    return S


def fit(degree, X, K, symmetry, deadline, iterations, continuation):
    S = system(degree,X,K,symmetry)
    p = S.p[S.mask].copy()
    desired = S.target.copy()
    initial = S.evaluate(p,False)[0]+desired
    best = float('inf')
    class Budget(Exception): pass
    def fun(t):
        nonlocal best
        if time.monotonic() > deadline:
            raise Budget()
        f = S.evaluate(t, False)[0][1:]
        best = min(float(np.linalg.norm(f)), best)
        return f
    def solve(p):
        from types import SimpleNamespace
        from scipy.linalg import cho_factor, cho_solve
        damping=1e-8
        for iteration in range(iterations):
            f=fun(p)
            if np.linalg.norm(f)<8e-14: break
            J=S.evaluate(p,True)[1][1:]
            # Compute minimum-norm damped Newton update in the row space.
            A=J@J.T
            d=np.diag_indices_from(A)
            n0=np.linalg.norm(f)
            accepted=False
            for retry in range(8):
                B=A.copy(); B[d]+=damping
                delta=-J.T@cho_solve(cho_factor(B,check_finite=False),f,check_finite=False)
                for alpha in (1.,.5,.25,.125,.0625):
                    q=np.clip(p+alpha*delta,S.lo+1e-9,S.hi-1e-9)
                    ff=fun(q)
                    if np.linalg.norm(ff)<n0:
                        p=q; damping=max(damping/3,1e-12); accepted=True; break
                if accepted: break
                damping*=10
            if not accepted: break
        return SimpleNamespace(x=p,fun=fun(p),nfev=iteration+1)
    try:
        t=0.
        step=.25 if continuation else 1.
        while t<1:
            nxt=min(1.,t+step)
            S.target=(1-nxt)*initial+nxt*desired
            sol=solve(p)
            norm=float(np.linalg.norm(sol.fun))
            print('stage',nxt,'norm',norm,'iter',sol.nfev,flush=True)
            if norm<(3e-13 if nxt==1. else 1e-8):
                p=sol.x
                t=nxt
                step=min(1.,step*1.5)
            else:
                if not continuation: return None,norm
                step*=.5
                if step<.015625: return None,norm
        return S.expanded(p)[0],norm
    except Budget:
        return None,best


def add_points(X,K,n,symmetry,seed):
    order=len(transforms(symmetry))
    pool=qmc.Halton(3,scramble=True,seed=seed).random(2048)
    radius=np.sqrt(pool[:,0])*.995
    az=pool[:,1]*2*np.pi/order
    P=np.column_stack((radius*np.cos(az),radius*np.sin(az),1.99*pool[:,2]-.995))
    # Greedy fill of holes among all orbit images.
    G=transforms(symmetry)
    while int(K.sum())<n:
        expanded=np.concatenate([X@g.T for g in G],axis=0)
        ds=cKDTree(expanded).query(P)[0]
        d=ds*np.minimum(.6,np.minimum(1-np.linalg.norm(P[:,:2],axis=1),1-np.abs(P[:,2])))**.25
        i=np.argmax(d)
        X=np.vstack((X,P[i]))
        K=np.r_[K,order]
    return X,K


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True)
    p.add_argument('--union-rotate',type=float,help='Append an azimuthally rotated, height-reflected copy of the input rule')
    p.add_argument('--jitter-close',action='store_true',help='Perturb height of near-coincident representatives before refit')
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--points',type=int,required=True)
    p.add_argument('--symmetry',default='c3',choices=['central','c3','none'])
    p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=20261230)
    p.add_argument('--seconds',type=float,default=90)
    p.add_argument('--iterations',type=int,default=120)
    p.add_argument('--tries',type=int,default=5)
    p.add_argument('--continuation',action='store_true')
    a=p.parse_args()
    src=load_rule(a.source)
    X,_,K=compress(src,a.symmetry)
    if a.union_rotate is not None:
        c,s=np.cos(a.union_rotate),np.sin(a.union_rotate)
        X=np.vstack((X,X@np.array([[c,-s,0],[s,c,0],[0,0,-1.]]).T))
        K=np.tile(K,2)
    if a.jitter_close:
        d=cKDTree(X).query(X,k=2)[0][:,1]
        idx=np.flatnonzero(d<.003)
        X[idx,2]+=np.random.default_rng(42).normal(0,.01,len(idx))
        X[:,2]=np.clip(X[:,2],-.99,.99)
    if (a.points-int(K.sum()))%len(transforms(a.symmetry)) or a.points<int(K.sum()):
        p.error('incompatible target point count')
    X,K=add_points(X,K,a.points,a.symmetry,a.seed)
    deadline=time.monotonic()+a.seconds
    old=src.get('reproduce',{})
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    def save(X,K,norm):
        N=int(K.sum())
        full,_=expand('cylinder',X,K/N,K,a.symmetry)
        ww=np.full(N,2*math.pi/N)
        ok,res,margin=verify('cylinder',a.degree,full,ww)
        if not ok:
            print('rejected',N,res,margin,flush=True)
            return False
        print('accepted',a.degree,N,'orth',norm,'mono',res,'margin',margin,flush=True)
        for fam,tag in [('equal_weights','EQW')]:
            rid=f'CA-Y3-{a.degree:02d}-{N}-PI-{tag}'
            r=dict(id=rid,family=fam,domain='cylinder',dimension=3,degree=a.degree,points=N,quality='PI',status='numerical',origin='found',author='ChatGPT (AI-assisted)',method=f'Equal-mass {a.symmetry} polar continuation of orthonormal cylinder moments with Halton hole filling and orbit deletion, from {src["id"]}. '+src.get('method',''),reproduce=dict(script='code/cylinder_equal_newton.py',seed=old.get('seed') if old.get('seed') is not None else a.seed,command=(old['command']+' && ' if old.get('command') else '')+'python code/cylinder_equal_newton.py '+shlex.join(sys.argv[1:])),nodes=full.tolist(),weights=ww.tolist(),residual_reported=res)
            (out/(rid+'.json')).write_text(dumps_rule(r))
        return True
    X0,norm=fit(a.degree,X,K,a.symmetry,deadline,a.iterations,a.continuation)
    print('initial',int(K.sum()),norm,flush=True)
    if X0 is None or not save(X0,K,norm):
        return
    X=X0
    while time.monotonic()<deadline:
        D=np.full((len(X),len(X)),np.inf)
        for g in transforms(a.symmetry):
            D=np.minimum(D,np.linalg.norm(X[:,None,:]-(X@g.T)[None,:,:],axis=-1))
        np.fill_diagonal(D,np.inf)
        order=np.argsort(np.min(D,axis=1))
        accepted=False
        for i in order[:a.tries]:
            if time.monotonic()>deadline:
                break
            A=np.delete(X,i,axis=0)
            B=np.delete(K,i)
            x,norm=fit(a.degree,A,B,a.symmetry,deadline,a.iterations,False)
            print('delete',int(B.sum()),'orbit',i,'norm',norm,flush=True)
            if x is not None and save(x,B,norm):
                X,K=x,B
                accepted=True
                break
        if not accepted:
            break


if __name__=='__main__':
    main()
