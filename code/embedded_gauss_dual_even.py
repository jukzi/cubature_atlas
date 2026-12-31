#!/usr/bin/env python3
"""Unrestricted joint positive Hermite fit of even Gaussian embedded rules."""
import argparse
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from embedded_gauss_odd import basis, interp, atlas, load_rule, write_rule

def fit(dom,d,q,n,k,rng,seconds,source,lower=None):
    EH=np.array(list(interp.indices(q,d)))
    EL=np.array(list(interp.indices(q-2,d)))
    rh=(EH.sum(1)==0).astype(float)
    rl=(EL.sum(1)==0).astype(float)
    p=n*d
    deadline=time.monotonic()+seconds
    best=np.inf
    t=0
    while time.monotonic()<deadline:
        x=np.asarray(source["nodes"]).copy()
        w=np.asarray(source["weights"]).copy()
        while len(w)>n:
            i=int(np.argmin(w*rng.uniform(.25,4,len(w))))
            x=np.delete(x,i,axis=0)
            w=np.delete(w,i)
        while len(w)<n:
            i=int(rng.choice(len(w),p=w/w.sum()))
            x=np.vstack([x,x[i]+rng.normal(0,.35,d)])
            w=np.r_[w,w[i]/2]
            w[i]/=2
        order=np.argsort(-w) if t==0 else rng.choice(n,n,replace=False,p=w/w.sum())
        x=x[order]+rng.normal(0,.03+.03*(t%3),x.shape)
        w=w[order]/w.sum()
        z=np.r_[x.ravel(),w*n,w[:k]/w[:k].sum()*k]
        if lower is not None:
            lp=np.asarray(lower["nodes"]).copy()
            lw=np.asarray(lower["weights"]).copy()
            while len(lw)>k:
                j=int(np.argmin(lw))
                lp=np.delete(lp,j,axis=0)
                lw=np.delete(lw,j)
            while len(lw)<k:
                j=int(rng.choice(len(lw),p=lw/lw.sum()))
                lp=np.vstack([lp,lp[j]+rng.normal(0,.15,d)])
                lw=np.r_[lw,lw[j]/2]
                lw[j]/=2
            Q=np.linalg.qr(rng.normal(size=(d,d)))[0] if t else np.eye(d)
            lp=lp@Q
            from scipy.optimize import linear_sum_assignment
            ii,jj=linear_sum_assignment(np.linalg.norm(x[:,None]-lp[None,:],axis=2))
            indices=ii[np.argsort(jj)]
            order=np.r_[indices,[i for i in range(n) if i not in indices]].astype(int)
            x,w=x[order],w[order]
            x[:k]=(x[:k]+lp)/2
            z=np.r_[x.ravel(),w*n,lw/lw.sum()*k]
        def ev(z,jac=False):
            if time.monotonic()>deadline:raise TimeoutError
            x=z[:p].reshape(n,d)
            w=z[p:p+n]/n
            v=z[p+n:]/k
            H,DH=basis(q,x,EH)
            L,DL=basis(q-2,x[:k],EL)
            if not jac:return np.r_[H@w-rh,L@v-rl]
            J=np.zeros((len(EH)+len(EL),p+n+k))
            J[:len(EH),:p]=(DH*w[None,:,None]).reshape(len(EH),p)
            J[:len(EH),p:p+n]=H/n
            J[len(EH):,:k*d]=(DL*v[None,:,None]).reshape(len(EL),k*d)
            J[len(EH):,p+n:]=L/k
            return J
        try:
            s=least_squares(ev,z,jac=lambda z:ev(z,True),bounds=(np.r_[np.full(p,-np.inf),np.full(n+k,1e-8)],np.inf),max_nfev=450,ftol=1e-13,gtol=1e-13,xtol=1e-13,x_scale='jac')
        except TimeoutError:break
        err=np.max(abs(s.fun))
        best=min(best,err)
        print(d,q,n,k,t,err,flush=True)
        t+=1
        if err>1e-12:continue
        X=s.x[:p].reshape(n,d)
        W=s.x[p:p+n]/n*atlas.VOL[dom]
        V=s.x[p+n:]/k*atlas.VOL[dom]
        if min(W)<1e-8 or min(V)<1e-8 or cKDTree(X).query(X,k=2)[0][:,1].min()<1e-6:continue
        if max(atlas.moment_residual(dom,q,X,W),atlas.moment_residual(dom,q-2,X[:k],V))>atlas.RES_TOL:continue
        if atlas.moment_residual(dom,q-1,X[:k],V)<=atlas.RES_TOL:continue
        return X,W,V
    print("FAILED",d,q,n,k,best,flush=True)
    return None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--high',type=int,nargs='+',required=True)
    p.add_argument('--low',type=int,nargs='+',required=True)
    p.add_argument('--seconds',type=float,default=10)
    p.add_argument('--seed',type=int,default=808)
    p.add_argument('--from-rule',type=Path,required=True)
    p.add_argument('--lower-rule',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=np.random.default_rng(a.seed)
    source=load_rule(a.from_rule)
    d,q,dom=source["dimension"],a.degree,source["domain"]
    a.out.mkdir(parents=True,exist_ok=True)
    for n in a.high:
        for k in a.low:
            if k>=n:continue
            r=fit(dom,d,q,n,k,rng,a.seconds,source,load_rule(a.lower_rule) if a.lower_rule else None)
            if r is None:continue
            X,W,V=r
            rid=f"CA-E{d}-{q:02d}-{n}-PI-EMB"
            cmd=shlex.join(['python','code/embedded_gauss_dual_even.py',*sys.argv[1:sys.argv.index('--out')],'--out','results'])
            rec=dict(id=rid,family="embedded",domain=dom,dimension=d,degree=q,points=n,quality="PI",status="proposed",origin="found",author="Cubature Atlas numerical search",method="Unrestricted positive joint orthonormal Hermite moment fitting with independent lower weights. Warm high rule: "+source.get("method",""),reproduce=dict(script="code/embedded_gauss_dual_even.py",seed=a.seed,command=cmd),nodes=X.tolist(),weights=W.tolist(),embedding=dict(degree=q-2,points=k,weights=[[i,float(w)] for i,w in enumerate(V)],status="found",quality="PI"))
            old=source.get("reproduce",{})
            if old.get("command"):rec["reproduce"]["command"]=old["command"]+" && "+cmd
            if old.get("seed") is not None:rec["reproduce"]["seed"]=[*np.atleast_1d(old["seed"]).tolist(),a.seed]
            write_rule(a.out/(rid+".json"),rec)
            print("FOUND",rid,k,flush=True)
            break
if __name__=="__main__":main()
