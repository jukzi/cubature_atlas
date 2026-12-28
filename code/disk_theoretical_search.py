"""Compact PI disk rules with prescribed polar mass w_i proportional to radius.

Fit all independent normalized Zernike moments in bounded radial-angle
coordinates, preferentially with antipodal pairs (zero odd moments). Uniform
radial stratification is the correct sampling measure for weights proportional
to r. All accepted weights are recomputed from actual physical coordinates.
"""
import argparse
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

from atlas_kernels import compiled
from disk_moment_kernels import _radial_impl

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import build_atlas as atlas
from rule_io import write_rule

def indices(degree, paired):
    return np.array([(l,m,sp) for l in range(1,degree+1)
                     if not paired or l%2==0
                     for m in range(l%2,l+1,2) for sp in range(1+(m>0))],dtype=np.int64)

def _tables(rows,p,F,D,E):
    for i in range(len(rows)):
        l,m,sp=rows[i]
        fac=math.sqrt((l+1)*(2 if m else 1))
        for j in range(len(p)):
            r,theta=p[j]
            v,d=_radial_impl(l,m,r)
            co=math.cos(m*theta);si=math.sin(m*theta)
            if sp:
                F[i,j]=fac*v*si;D[i,j]=fac*d*si;E[i,j]=fac*m*v*co
            else:
                F[i,j]=fac*v*co;D[i,j]=fac*d*co;E[i,j]=-fac*m*v*si

tables_fast=compiled(_tables)

def residual_jac(rows,p):
    r=(1-np.cos(p[:,0]))/2
    physical=np.column_stack((r,p[:,1]))
    F=np.empty((len(rows),len(r)));D=np.empty_like(F);E=np.empty_like(F)
    (tables_fast or _tables)(rows,physical,F,D,E)
    w=r/r.sum()
    residual=F@w
    J=np.empty((len(rows),len(r),2))
    J[:,:,0]=(D*w+(F-residual[:,None])/r.sum())*(np.sin(p[:,0])/2)
    J[:,:,1]=E*w
    return residual,J.reshape(len(rows),-1)

def start(count,paired,rng,restart):
    n=count//2 if paired else count
    r=(np.arange(n)+0.5)/n
    theta=(np.arange(n)*np.pi*(3-math.sqrt(5)))%(np.pi if paired else 2*np.pi)
    if restart:
        r=np.clip(r+rng.uniform(-.45/n,.45/n,n),1e-5,1-1e-5)
        theta+=rng.normal(0,.15,n)
    return np.column_stack((np.arccos(1-2*r),theta))

def fit(rows,p,deadline,iterations=240):
    p=p.copy();r,J=residual_jac(rows,p);damping=1e-3
    for _ in range(iterations):
        if max(abs(r))<=2e-14 or time.monotonic()>=deadline:break
        scale=1/np.maximum(np.linalg.norm(J,axis=0),.005)
        A=J*scale;H=A@A.T
        diag=np.mean(np.diag(H));cost=r@r
        for _ in range(12):
            try:
                step=-scale*(A.T@cho_solve(cho_factor(H+damping*diag*np.eye(len(r))),r))
            except np.linalg.LinAlgError:
                damping*=5;continue
            q=p+step.reshape(p.shape)*min(1.,.6/max(1e-100,np.max(abs(step))))
            q[:,0]=np.clip(q[:,0],.001,np.pi-.001)
            f,K=residual_jac(rows,q)
            if f@f<cost:
                p,r,J=q,f,K;damping=max(1e-13,damping/4);break
            damping*=5
        else:break
    return p,float(max(abs(r)))

def expand(p,paired):
    r=(1-np.cos(p[:,0]))/2
    X=r[:,None]*np.column_stack((np.cos(p[:,1]),np.sin(p[:,1])))
    if paired:X=np.concatenate((X,-X))
    rho=np.linalg.norm(X,axis=1);W=np.pi*rho/rho.sum()
    return X,W

def valid(degree,p,paired):
    X,W=expand(p,paired)
    if (atlas.quality(W.min(),atlas.margin("disk",X))!="PI"
        or cKDTree(X).query(X,k=2)[0][:,1].min()<1e-5
        or atlas.moment_residual("disk",degree,X,W)>atlas.RES_TOL
        or atlas.theoretical_weight_deviation("disk",X,W)>atlas.THEO_WEIGHT_TOL):
        return None
    return X,W

def ring_start(degree,count,deadline):
    """Use a fitted radial ring layout strictly as a warm start, never as output."""
    from disk_ring_fixed_search import fit as ring_fit
    m=2*((degree+2)//2)
    for k in range(max(degree//2, count//m), max(degree//2, count//m)+8):
        if time.monotonic()>=deadline:return None
        radius=(np.arange(k)+.5)/k
        theta=2*np.pi*np.mod(np.arange(k)*.6180339887498949,1.)
        result=ring_fit(radius,theta,m,"TW",degree,min(deadline,time.monotonic()+3))
        if result is not None:
            r,theta=result
            a=(theta[:,None]+2*np.pi*np.arange(m//2))/m
            return np.column_stack((np.repeat(np.arccos(1-2*r),m//2),a.ravel()))
    return None

def search(degree,count,tries,seed,seconds):
    deadline=time.monotonic()+seconds;rng=np.random.default_rng(seed)
    paired=True;rows=indices(degree,paired)
    count=max(4,count+count%2)
    target=count
    p=None
    for _ in range(tries):
        for j in range(2):
            q,err=fit(rows,start(count,paired,rng,j),deadline)
            print("disk",degree,"TW",count,"polar norm",err,flush=True)
            if err<=1e-12 and valid(degree,q,paired) is not None:p=q;break
            if time.monotonic()>=deadline:return
        if p is not None:break
        count=math.ceil(count*1.1/2)*2
    if p is None:
        p=ring_start(degree,target,deadline)
        if p is None:return
        # The ring layout is a seed only: emit a genuine reduced rule below.
    else:
        yield valid(degree,p,paired)
    # Removal of complete pairs, restoring exact fixed radius-dependent mass.
    stride=max(1,len(p)//12)
    while stride and time.monotonic()<deadline and 2*(len(p)-stride)>=len(rows):
        prev=len(p);X,_=expand(p,False)
        spacing=cKDTree(np.concatenate((X,-X))).query(X,k=2)[0][:,1]
        radius=np.linalg.norm(X,axis=1)
        for order in (np.argsort(spacing),np.argsort(radius),np.argsort(radius*spacing)):
            if time.monotonic()>=deadline:return
            q,err=fit(rows,np.delete(p,order[:stride],axis=0),deadline)
            print("disk",degree,"TW",2*len(q),"pair deletion norm",err,flush=True)
            if err<=1e-12 and valid(degree,q,paired) is not None:
                p=q;yield valid(degree,p,paired);break
        if len(p)==prev:stride//=2
    # The TW family does not require inversion symmetry. Try independent
    # one-node reductions too, rather than treating a failed pair as optimal.
    p=np.concatenate((p,p+np.array([0.,np.pi])))
    rows=indices(degree,False)
    while time.monotonic()<deadline and 2*(len(p)-1)>=len(rows):
        prev=len(p);X,_=expand(p,False)
        spacing=cKDTree(X).query(X,k=2)[0][:,1]
        radius=np.linalg.norm(X,axis=1)
        for k in dict.fromkeys((int(np.argmin(spacing)),int(np.argmin(radius)),int(np.argmin(radius*spacing)))):
            if time.monotonic()>=deadline:return
            q,err=fit(rows,np.delete(p,k,axis=0),deadline)
            print("disk",degree,"TW",len(q),"independent deletion norm",err,flush=True)
            if err<=1e-12 and valid(degree,q,False) is not None:
                p=q;yield valid(degree,p,False);break
        if len(p)==prev:break

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--target",type=int,required=True)
    parser.add_argument("--tries",type=int,default=3)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--seconds",type=float,default=90)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    if min(a.degree,a.target,a.tries,a.seconds)<=0:parser.error("positive parameters required")
    a.out.mkdir(parents=True,exist_ok=True)
    for X,W in search(a.degree,a.target,a.tries,a.seed,a.seconds):
        rid=f"CA-B2-{a.degree:02d}-{len(W)}-PI-TW"
        d=dict(id=rid,domain="disk",degree=a.degree,dimension=2,points=len(W),family="theoretical_weights",
               quality="PI",origin="found",status="proposed",author="Cubature Atlas numerical search",
               method="Uniform radial spiral, antipodal pairs, normalized Zernike moments with analytic prescribed-radius mass derivative; complete pair and independent node deletion and refit.",
               reproduce=dict(script="code/disk_theoretical_search.py",seed=a.seed,command="python "+shlex.join(sys.argv)),
               nodes=X.tolist(),weights=W.tolist())
        write_rule(a.out/(rid+".json"),d)
        print("Accepted",rid,flush=True)

if __name__=="__main__":main()
