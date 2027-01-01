"""Fit prescribed sqrt(1-r^2) disk weights in complete D2 orbits.

Axis orbits, general rectangular reflection orbits and an optional centre
allow independent radial and angular coordinates. Moment equations use the
orthogonal Zernike basis, with the density included in the analytic Jacobian.
"""
import argparse
import itertools
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.special import eval_jacobi
from scipy.spatial.distance import pdist

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_atlas as atlas
from atlas_symmetry import best_symmetric_rule
from rule_io import write_rule


def layouts(n, q):
    c=n%2
    for g in range((n-c)//4,-1,-1):
        a=(n-c-4*g)//2
        if n-c-4*g!=2*a:
            continue
        for x in range(a//2+1):
            yield c,x,a-x,g


def model(q, layout):
    center,x,y,g=layout
    m=np.array([m for m in range(0,q+1,2) for k in range(int(m==0),(q-m)//2+1)])[:,None]
    k=np.array([k for m in range(0,q+1,2) for k in range(int(m==0),(q-m)//2+1)])[:,None]
    e=m//2
    nr=x+y+g
    count=np.array([2]*(x+y)+[4]*g)
    normal=np.sqrt(2*k+m+1)
    C=center*np.where(m[:,0]==0,(-1.)**k[:,0]*normal[:,0],0.)
    def eval(z,jac=False):
        s=z[:nr]
        t=1-s*s
        angle=np.r_[np.zeros(x),np.full(y,np.pi/2),z[nr:]]
        P=eval_jacobi(k,0,m,2*t-1)
        D=np.where(k>0,(k+m+1)*eval_jacobi(np.maximum(k-1,0),1,m+1,2*t-1),0.)
        R=t**e*P
        dR=e*t**np.maximum(0,e-1)*P+t**e*D
        cos=np.cos(m*angle)
        mass=count*s
        total=mass.sum()+center
        vals=normal*R*cos
        r=(vals@mass+C)/total
        if not jac:return r
        J=(count*(vals-r[:,None])+mass*normal*cos*dR*(-2*s))/total
        K=-normal*R*m*np.sin(m*angle)*mass/total
        return np.c_[J,K[:,-g:]] if g else J
    return eval


def expand(layout,z):
    c,x,y,g=layout
    nr=x+y+g
    r=np.sqrt(1-z[:nr]**2)
    a=np.r_[np.zeros(x),np.full(y,np.pi/2),z[nr:]]
    p=[(0.,0.)] if c else []
    for j in range(nr):
        u=r[j]*np.cos(a[j])
        v=r[j]*np.sin(a[j])
        if j<x:p += [(u,0.),(-u,0.)]
        elif j<x+y:p += [(0.,v),(0.,-v)]
        else:p += [(i*u,k*v) for i,k in itertools.product((-1,1),repeat=2)]
    p=np.asarray(p)
    w=np.sqrt(1-np.sum(p*p,axis=1))
    w*=np.pi/w.sum()
    return p,w


def search(q,cap,seconds,seed,out,min_points=None):
    rng=np.random.default_rng(seed)
    end=time.monotonic()+seconds
    m=q//2
    nrows=sum(1 for a in range(0,q+1,2) for k in range(int(a==0),(q-a)//2+1))
    # Start near the degrees-of-freedom count, then fit larger and smaller.
    start=2*nrows
    rank=(m+1)*(m+2)//2
    lower=max(rank,min_points if min_points is not None else start-4)
    best=cap+1
    best_key=None
    best_by_n={}
    count=0
    out.mkdir(parents=True,exist_ok=True)
    for trial in range(32):
        candidates=((n,lay) for n in range(lower,min(cap,best)+1) for lay in layouts(n,q))
        for n,lay in candidates:
            if time.monotonic()>end:
                print("summary",q,count,sorted(best_by_n.items()),flush=True)
                return
            if n>best:continue
            c,x,y,g=lay
            nr=x+y+g
            fun=model(q,lay)
            # stratified radial mass starts with random assignment to orbit
            # types, and independent interior angular representatives.
            t=(np.arange(nr)+rng.uniform(.1,.9,nr))/nr
            t=t[rng.permutation(nr)]
            s=np.sqrt(1-t)
            a=rng.uniform(.08,math.pi/2-.08,g)
            z=np.r_[s,a]
            low=np.r_[np.full(nr,1e-5),np.full(g,1e-5)]
            high=np.r_[np.full(nr,1-1e-6),np.full(g,math.pi/2-1e-5)]
            deadline=min(end,time.monotonic()+.5)
            def evaluate(z,jac=False):
                if time.monotonic()>deadline:raise TimeoutError
                return fun(z,jac)
            try:
                res=least_squares(evaluate,z,jac=lambda z:evaluate(z,True),bounds=(low,high),
                   max_nfev=240,x_scale='jac',ftol=1e-13,gtol=1e-13,xtol=1e-13)
            except TimeoutError:continue
            count+=1
            err=max(abs(res.fun))
            if err<best_by_n.get(n,math.inf):
                best_by_n[n]=err
                print(q,n,lay,trial,err,flush=True)
            if err>1e-12:continue
            p,w=expand(lay,res.x)
            sep=pdist(p).min()
            margin=atlas.margin("disk",p)
            if sep<1e-5 or margin<1e-7:continue
            residual=atlas.moment_residual("disk",q,p,w)
            density=atlas.theoretical_weight_deviation("disk",p,w)
            if residual>atlas.RES_TOL or density>atlas.THEO_WEIGHT_TOL:continue
            ranking=(n,float(np.dot(w,w)), -float(min(w)), -float(margin), -float(sep))
            if best_key is not None and ranking>=best_key:continue
            rid=f"CA-B2-{q:02d}-{n}-PI-STW"
            cmd=shlex.join(["python","code/disk_theoretical_orbits.py","--degree",str(q),"--max-points",str(cap),"--seconds",str(seconds),"--seed",str(seed),"--out","results"]+(["--min-points",str(min_points)] if min_points is not None else []))
            rec=dict(id=rid,family="symmetric_theoretical_weights",domain="disk",dimension=2,degree=q,points=n,quality="PI",origin="found",status="proposed",author="Cubature Atlas numerical search",method="Fully D2 reflection-symmetric Zernike fit on independent circular axis/reflection orbits with prescribed sqrt(1-r^2) density and analytic Jacobian.",reproduce=dict(script="code/disk_theoretical_orbits.py",seed=seed,command=cmd),nodes=p.tolist(),weights=w.tolist())
            if not best_symmetric_rule(dict(rec)):continue
            write_rule(out/(rid+".json"),rec)
            print("FOUND",rid,lay,residual,density,margin,sep,flush=True)
            best=n
            best_key=ranking
    print("summary",q,count,sorted(best_by_n.items()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--max-points",type=int,required=True)
    p.add_argument("--min-points",type=int)
    p.add_argument("--seconds",type=float,default=60)
    p.add_argument("--seed",type=int,default=3401)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    search(a.degree,a.max_points,a.seconds,a.seed,a.out,a.min_points)
