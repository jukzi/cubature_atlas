"""Prescribed weights on concentric rotationally invariant disk rules."""
import argparse
import shlex
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.special import eval_legendre, eval_jacobi, expit
from disk_moment_kernels import fixed_ring_tables,fixed_ring_fast
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_atlas as atlas
from rule_io import load_rule,write_rule


def values(r,angles,m,mode,degree):
    if fixed_ring_fast is not None:
        F,D,E=fixed_ring_tables(r,angles,m,degree)
    else:
        t=r*r
        k=np.arange(1,degree//2+1)[:,None]
        norm=np.sqrt(2*k+1)
        F=norm*eval_legendre(k,2*t-1)
        D=norm*(k+1)*eval_jacobi(k-1,1,1,2*t-1)*2*r
        E=np.zeros_like(F)
        if m<=degree:
            k=np.arange((degree-m)//2+1)[:,None]
            norm=np.sqrt(2*k+m+1)
            P=eval_jacobi(k,0,m,2*t-1)
            dP=np.where(k>0,(k+m+1)*eval_jacobi(np.maximum(k-1,0),1,m+1,2*t-1),0)
            H=norm*r**m*P
            dH=norm*(m*r**(m-1)*P+2*r**(m+1)*dP)
            cs=np.cos(angles)
            sn=np.sin(angles)
            F=np.vstack((F,H*cs,H*sn))
            D=np.vstack((D,dH*cs,dH*sn))
            E=np.vstack((E,-H*sn,H*cs))
    z=np.sqrt(np.maximum(1-r*r,1e-30))
    w=z/z.sum() if mode=="TW" else np.full(len(r),1/len(r))
    residual=F@w
    J=D*w
    if mode=="TW":
        J-=(F-residual[:,None])*(r/z/z.sum())
    return residual,J,E*w


def fit(r,theta,m,mode,degree,deadline,maxiter=300):
    n=len(r)
    u=np.log(np.clip(r,1e-8,1-1e-8)/np.clip(1-r,1e-8,1-1e-8))
    x=np.r_[u,theta] if m<=degree else u
    def calc(x):
        rr=expit(x[:n])
        aa=x[n:] if m<=degree else theta
        f,A,B=values(rr,aa,m,mode,degree)
        A*=rr*(1-rr)
        return f,np.column_stack((A,B)) if m<=degree else A
    f,J=calc(x)
    mu=1e-4
    for _ in range(maxiter):
        if max(abs(f))<=2e-14 or time.monotonic()>deadline:
            break
        s=1/np.maximum(np.linalg.norm(J,axis=0),.01)
        A=J*s
        H=A@A.T
        diag=np.trace(H)/len(H)
        for k in range(10):
            try:
                dx=-s*(A.T@cho_solve(cho_factor(H+mu*diag*np.eye(len(H)),lower=True),f))
            except np.linalg.LinAlgError:
                mu*=5
                continue
            v=x+min(1.,1./max(1e-100,np.max(abs(dx))))*dx
            v[:n]=np.clip(v[:n],-18,18)
            g,K=calc(v)
            if g@g<f@f:
                x,f,J=v,g,K
                mu=max(mu/3,1e-14)
                break
            mu*=5
        else:
            break
    err=max(abs(f))
    print("fit",n*m,"max",err,flush=True)
    if err>1e-13:
        return None
    r=expit(x[:n])
    theta=x[n:] if m<=degree else theta
    if m>degree:
        # The phases are free once each ring cancels all angular moments.
        order=np.argsort(r)
        theta=np.empty(n)
        theta[order]=2*np.pi*np.mod(np.arange(n)*.6180339887498949,1.)
    return r,theta


def expand(r,theta,m,mode):
    a=(theta[:,None]+2*np.pi*np.arange(m))/m
    X=np.stack((r[:,None]*np.cos(a),r[:,None]*np.sin(a)),axis=2).reshape(-1,2)
    rho=np.sqrt(np.maximum(1-(X*X).sum(1),0)) if mode=="TW" else np.ones(len(X))
    W=np.pi*rho/rho.sum()
    return X,W


def check(r,theta,m,mode,degree):
    X,W=expand(r,theta,m,mode)
    sep=cKDTree(X).query(X,k=2)[0][:,1].min()
    margin=atlas.margin("disk",X)
    mono=atlas.moment_residual("disk",degree,X,W)
    print("geometry",len(W),"nearest",sep,"margin",margin,"mono",mono,flush=True)
    if sep<1e-5 or margin<=0 or W.min()<=0 or mono>atlas.RES_TOL:
        return None
    return X,W


def repair(r,theta,m,mode,degree,deadline,rng):
    for attempt in range(12):
        points=check(r,theta,m,mode,degree)
        if points is not None:
            return r,theta,points
        if time.monotonic()>deadline or m>degree:
            return None
        X,_=expand(r,theta,m,mode)
        d,i=cKDTree(X).query(X,k=2)
        bad=np.flatnonzero(d[:,1]<1e-5)
        if not len(bad):
            return None
        # Perturb one of each close pair and refit the unchanged moments.
        ids=np.unique(np.maximum(bad//m,i[bad,1]//m))
        r=r.copy()
        theta=theta.copy()
        r[ids]=np.clip(r[ids]+rng.normal(0,.0001,len(ids)),1e-7,1-1e-7)
        theta[ids]+=rng.uniform(.1,.8,len(ids))*rng.choice([-1,1],len(ids))
        trial=fit(r,theta,m,mode,degree,min(deadline,time.monotonic()+15))
        if trial is None:
            return None
        r,theta=trial
    return None


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--from-rule",type=Path,required=True)
    a.add_argument("--mode",choices=("EQW","TW"),required=True)
    a.add_argument("--degree",type=int,default=51)
    a.add_argument("--angles",type=int,choices=(26,52),required=True)
    a.add_argument("--seed",type=int,default=42)
    a.add_argument("--seconds",type=int,default=180)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--repeat",type=int,default=1)
    a.add_argument("--drop-batch",type=int,default=1)
    a.add_argument("--min-points",type=int,default=2275)
    p=a.parse_args()
    src=load_rule(p.from_rule)
    rng=np.random.default_rng(p.seed)
    if src["domain"]=="disk":
        X=np.asarray(src["nodes"])
        if len(X)%p.angles:
            a.error("warm disk rule must consist of complete consecutive rings")
        ring=X.reshape(-1,p.angles,2)
        r=np.linalg.norm(ring,axis=2).mean(1)
        theta=p.angles*np.arctan2(ring[:,0,1],ring[:,0,0])
        predicted,_=expand(r,theta,p.angles,p.mode)
        # Ring order is arbitrary in the plane, so compare the point sets.
        if cKDTree(predicted).query(X)[0].max()>1e-10:
            a.error("warm disk rule does not have the requested ring order")
    elif src["domain"]=="interval":
        x=np.sort(np.asarray(src["nodes"])[:,0])
        r=np.sqrt((1+x)/2) if p.mode=="EQW" else np.sqrt(1-((1-x)/2)**2)
        if p.repeat>1:
            r=np.sort(np.repeat(r,p.repeat))
            r=np.clip(r+rng.normal(0,.0001,len(r)),1e-6,1-1e-6)
        theta=np.pi*(np.arange(len(r))%2)
        if p.angles<=p.degree:
            theta+=rng.normal(0,.03,len(r))
    else:
        a.error("expected a proven interval or a warm disk rule")
    end=time.monotonic()+p.seconds
    p.out.mkdir(parents=True,exist_ok=True)
    cmd=shlex.join(["python","code/disk_ring_fixed_search.py","--from-rule",str(p.from_rule),"--mode",p.mode,"--degree",str(p.degree),"--angles",str(p.angles),"--seed",str(p.seed),"--seconds",str(p.seconds),"--out",str(p.out),"--repeat",str(p.repeat),"--drop-batch",str(p.drop_batch),"--min-points",str(p.min_points)])
    if src.get("reproduce",{}).get("command"):
        cmd=src["reproduce"]["command"]+" && "+cmd
    family="equal_weights" if p.mode=="EQW" else "theoretical_weights"
    start=len(r)*p.angles
    result=fit(r,theta,p.angles,p.mode,p.degree,min(end,time.monotonic()+45))
    if result is None:
        return
    r,theta=result
    repaired=repair(r,theta,p.angles,p.mode,p.degree,end,rng)
    if repaired is None:
        return
    r,theta,points=repaired
    def save(X,W):
        n=len(W)
        rid=f"CA-B2-{p.degree:02d}-{n}-PI-{p.mode}"
        rule=dict(id=rid,domain="disk",degree=p.degree,dimension=2,points=n,family=family,quality="PI",symmetry=atlas.rule_symmetry_key(dict(domain="disk",nodes=X,weights=W)),origin="found",status="proposed",author="Cubature Atlas numerical search",method=f"Radial equal-weight interval start from {src['id']}, {p.angles} uniformly spaced angles per ring; fixed {p.mode} weights, shifted Legendre radial and Zernike angular moment refit with analytic Jacobian; genuine ring deletion {start} to {n}. "+src.get("method",""),reproduce=dict(script="code/disk_ring_fixed_search.py",seed=p.seed,command=cmd),nodes=X.tolist(),weights=W.tolist())
        write_rule(p.out/(rid+".json"),rule)
        print("Accepted",rid,flush=True)
    save(*points)
    while time.monotonic()<end and (len(r)-p.drop_batch)*p.angles>=p.min_points:
        d=cKDTree(r[:,None]).query(r[:,None],k=2)[0][:,1]
        order=np.argsort(d,kind="stable")
        for j in range(min(8,len(r)-p.drop_batch+1)):
            if time.monotonic()>end:
                return
            keep=np.ones(len(r),dtype=bool)
            keep[order[j:j+p.drop_batch]]=False
            trial=fit(r[keep],theta[keep],p.angles,p.mode,p.degree,min(end,time.monotonic()+20))
            if trial is None:
                continue
            repaired=repair(*trial,p.angles,p.mode,p.degree,min(end,time.monotonic()+20),rng)
            if repaired is not None:
                r,theta,pp=repaired
                save(*pp)
                break
        else:
            break


if __name__=="__main__":
    main()
