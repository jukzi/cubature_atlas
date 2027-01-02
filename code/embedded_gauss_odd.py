#!/usr/bin/env python3
"""Antipodal joint Hermite-moment fitting of odd Gaussian embedded pairs."""
import argparse
import math
import shlex
import time
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import add_interpolation as interp
import build_atlas as atlas
from rule_io import write_rule,load_rule

def basis(degree,x,exps):
    d=len(exps[0])
    h=np.empty((degree+1,*x.shape))
    h[0]=1
    h[1]=np.sqrt(2)*x
    for p in range(2,degree+1):
        h[p]=np.sqrt(2/p)*x*h[p-1]-np.sqrt((p-1)/p)*h[p-2]
    mats=[h[exps[:,i],:,i] for i in range(d)]
    A=np.prod(mats,axis=0)
    B=[]
    for i in range(d):
        derivative=h[np.maximum(exps[:,i]-1,0),:,i]*np.sqrt(2*exps[:,i,None])
        B.append(derivative*np.prod([mats[j] for j in range(d) if i!=j],axis=0))
    return A,np.stack(B,axis=2)

def fit(d,q,m,l,rng,seconds,tries,source=None,lower=None):
    EH=np.array([e for e in interp.indices(q,d) if sum(e)%2==0])
    EL=np.array([e for e in interp.indices(q-2,d) if sum(e)%2==0])
    rh=(EH.sum(1)==0).astype(float)
    rl=(EL.sum(1)==0).astype(float)
    p=m*d
    deadline=time.monotonic()+seconds
    best=np.inf
    for t in range(tries):
        if time.monotonic()>deadline: break
        # Both formulas integrate the standard Gaussian with unit mass.
        x=rng.normal(size=(m,d))
        x/=np.linalg.norm(x,axis=1)[:,None]
        x*=np.sqrt(rng.chisquare(d,size=m)/2)[:,None]*rng.uniform(.8,2,size=(m,1))
        if source:
            x0=np.asarray(source["nodes"])
            w0=np.asarray(source["weights"])
            taken=set()
            xx=[]
            ww=[]
            for i in range(len(x0)):
                if i in taken:continue
                j=int(np.argmin(np.linalg.norm(x0+x0[i],axis=1)))
                if i==j or j in taken:continue
                taken.update([i,j])
                xx.append((x0[i]-x0[j])/2)
                ww.append(w0[i]+w0[j])
            if len(xx):
                x0=np.array(xx)
                w0=np.array(ww)
                if len(x0)>m:
                    ii=np.argsort(w0)[-m:]
                    x0,w0=x0[ii],w0[ii]
                while len(w0)<m:
                    i=int(rng.choice(len(w0),p=w0/w0.sum()))
                    x0=np.vstack([x0,x0[i]+rng.normal(0,.35,d)])
                    w0=np.r_[w0,w0[i]/2]
                    w0[i]/=2
                ix=np.argsort(-w0) if t==0 else rng.choice(m,size=m,replace=False,p=w0/w0.sum())
                x=x0[ix]+rng.normal(0,.03+.04*(t%3),x0.shape)
                w0=w0[ix]/w0.sum()
                z=np.r_[x.ravel(),w0*m,w0[:l]/w0[:l].sum()*l]
            else:z=np.r_[x.ravel(),np.ones(m),np.ones(l)]
        else:z=np.r_[x.ravel(),np.ones(m),np.ones(l)]
        if lower:
            px=np.asarray(lower["nodes"])
            pw=np.asarray(lower["weights"])
            taken=set()
            lp=[]
            lw=[]
            for i in range(len(px)):
                if i in taken:continue
                j=int(np.argmin(np.linalg.norm(px+px[i],axis=1)))
                if i==j or j in taken:continue
                taken.update([i,j])
                lp.append((px[i]-px[j])/2)
                lw.append(pw[i]+pw[j])
            lp,lw=np.array(lp),np.array(lw)
            if len(lp)>l:
                ix=np.argsort(lw)[-l:]
                lp,lw=lp[ix],lw[ix]
            while len(lw)<l:
                i=int(rng.choice(len(lw),p=lw/lw.sum()))
                lp=np.vstack([lp,lp[i]+rng.normal(0,.15,d)])
                lw=np.r_[lw,lw[i]/2]
                lw[i]/=2
            Q=np.linalg.qr(rng.normal(size=(d,d)))[0]
            lp=lp@Q
            x=z[:p].reshape(m,d)
            w=z[p:p+m]/m
            D=np.minimum(np.linalg.norm(x[:,None]-lp[None,:],axis=2),np.linalg.norm(x[:,None]+lp[None,:],axis=2))
            from scipy.optimize import linear_sum_assignment
            ii,jj=linear_sum_assignment(D)
            indices=ii[np.argsort(jj)]
            order=np.r_[indices,[i for i in range(m) if i not in indices]].astype(int)
            x,w=x[order],w[order]
            sign=np.sign(np.sum(x[:l]*lp,axis=1))
            sign[sign==0]=1
            x[:l]=(x[:l]*sign[:,None]+lp)/2
            z=np.r_[x.ravel(),w*m,lw/lw.sum()*l]
        def ev(z,jac=False):
            if time.monotonic()>deadline: raise TimeoutError
            x=z[:p].reshape(m,d)
            w=z[p:p+m]/m
            v=z[p+m:]/l
            H,DH=basis(q,x,EH)
            L,DL=basis(q-2,x[:l],EL)
            if not jac: return np.r_[H@w-rh,L@v-rl]
            J=np.zeros((len(EH)+len(EL),p+m+l))
            J[:len(EH),:p]=(DH*w[None,:,None]).reshape(len(EH),p)
            J[:len(EH),p:p+m]=H/m
            J[len(EH):,:l*d]=(DL*v[None,:,None]).reshape(len(EL),l*d)
            J[len(EH):,p+m:]=L/l
            return J
        try:
            s=least_squares(ev,z,jac=lambda z:ev(z,True),bounds=(np.r_[np.full(p,-np.inf),np.full(m+l,1e-8)],np.inf),max_nfev=700,ftol=1e-13,gtol=1e-13,xtol=1e-13,x_scale='jac')
        except TimeoutError: break
        err=np.max(abs(s.fun))
        best=min(best,err)
        print(d,q,m*2,l*2,t,err,flush=True)
        if err>1e-12:continue
        X=s.x[:p].reshape(m,d)
        X=np.stack([X,-X],axis=1).reshape(2*m,d)
        W=np.repeat(s.x[p:p+m]/m/2,2)*math.pi**(d/2)
        V=np.repeat(s.x[p+m:]/l/2,2)*math.pi**(d/2)
        dom={2:"plane_gauss",3:"space_gauss",4:"hyperspace_gauss"}[d]
        if min(W)<1e-8 or min(V)<1e-8 or cKDTree(X).query(X,k=2)[0][:,1].min()<1e-6:continue
        if max(atlas.moment_residual(dom,q,X,W),atlas.moment_residual(dom,q-2,X[:2*l],V))>atlas.RES_TOL:continue
        if atlas.moment_residual(dom,q-1,X[:2*l],V)<=atlas.RES_TOL:continue
        return X,W,V
    print("FAILED",d,q,m*2,l*2,best,flush=True)
    return None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dimension',type=int,required=True,choices=[2,3,4])
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--high',type=int,nargs='+',required=True)
    p.add_argument('--low',type=int,nargs='+',required=True)
    p.add_argument('--seconds',type=float,default=10)
    p.add_argument('--tries',type=int,default=10)
    p.add_argument('--seed',type=int,default=804)
    p.add_argument('--from-rule',type=Path)
    p.add_argument('--lower-rule',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=np.random.default_rng(a.seed)
    d,q=a.dimension,a.degree
    dom={2:"plane_gauss",3:"space_gauss",4:"hyperspace_gauss"}[d]
    a.out.mkdir(parents=True,exist_ok=True)
    for n in a.high:
        for k in a.low:
            if k>=n or n%2 or k%2:continue
            r=fit(d,q,n//2,k//2,rng,a.seconds,a.tries,load_rule(a.from_rule) if a.from_rule else None,load_rule(a.lower_rule) if a.lower_rule else None)
            if r is None:continue
            X,W,V=r
            rid=f"CA-E{d}-{q:02d}-{n}-PI-EMB"
            cmd=shlex.join(['python','code/embedded_gauss_odd.py',*sys.argv[1:sys.argv.index('--out')],'--out','results'])
            rec=dict(id=rid,family="embedded",domain=dom,dimension=d,degree=q,points=n,quality="PI",status="proposed",origin="found",author="Cubature Atlas numerical search",method="Antipodal positive joint orthonormal Hermite moment fitting with independent lower weights.",reproduce=dict(script="code/embedded_gauss_odd.py",seed=a.seed,command=cmd),nodes=X.tolist(),weights=W.tolist(),embedding=dict(degree=q-2,points=k,weights=[[i,float(w)] for i,w in enumerate(V)],status="found",quality="PI"))
            if a.from_rule:
                original=load_rule(a.from_rule)
                rec["method"]+=" Warm high rule: "+original.get("method","")
                old=original.get("reproduce",{})
                if old.get("command"):rec["reproduce"]["command"]=old["command"]+" && "+cmd
                if old.get("seed") is not None:rec["reproduce"]["seed"]=[*np.atleast_1d(old["seed"]).tolist(),a.seed]
            write_rule(a.out/(rid+".json"),rec)
            print("FOUND",rid,k,flush=True)
            break
if __name__=="__main__":main()
