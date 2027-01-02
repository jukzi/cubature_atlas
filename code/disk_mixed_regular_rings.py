"""Equal-weight disk cubature consisting of genuinely regular concentric polygons.

Each even ring has an angle offset 0 or pi/m, so every rule contains D2.
Only Zernike rows whose angular frequency divides a ring size survive.
Enumerate integer ring counts and optimize their distinct radii; no point
may be moved off its circle or change its equal weight.
"""
import argparse
from functools import lru_cache
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
from scipy.special import eval_jacobi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_atlas as atlas
from atlas_symmetry import rule_symmetry_key, best_symmetric_rule
from rule_io import write_rule


def partitions(n, minimum=1):
    if n == 0:
        yield ()
    for k in range(minimum,n+1):
        for rest in partitions(n-k,k):
            yield (k,)+rest


def rows(q, sizes):
    r=[]
    for m in range(0,q+1,2):
        active = np.ones(len(sizes),bool) if m==0 else sizes<=m
        if m:
            active &= (m%sizes)==0
            if not active.any():
                continue
        for k in range(int(m==0),(q-m)//2+1):
            r.append((m,k,active))
    return r


def admissible(q, n, r):
    # For distinct radii, signed radial moments with a fixed harmonic need
    # more participating rings than the number of moment equations.
    counts=np.unique([m for m,k,a in r])
    for m in counts:
        if m and sum(next(a for mm,k,a in r if mm==m)) <= (q-m)//2+1:
            return False
    return n >= len(r)-1


def fit(q, sizes, center, phases, t, maxiter):
    n=sum(sizes)+center
    sizes=np.asarray(sizes)
    rr=rows(q,sizes)
    if not rr:
        return None,math.inf
    m=np.asarray([m for m,k,a in rr])[:,None]
    k=np.asarray([k for m,k,a in rr])[:,None]
    A=np.asarray([a for m,k,a in rr])*(sizes/n)
    angular=np.where(m==0,1.,np.cos(m*(np.pi*phases/sizes)))
    A*=angular
    norm=np.sqrt(2*k+m+1)
    A*=norm
    rhs=-center/n*np.where(m[:,0]==0,(-1.)**k[:,0]*norm[:,0],0.)
    # Every active angular harmonic must have both signs.
    if any(not(np.any(a>0) and np.any(a<0)) for a,mm in zip(A,m[:,0]) if mm):
        return None,math.inf
    e=m//2
    def fun(t,jac=False):
        z=2*t-1
        P=eval_jacobi(k,0,m,z)
        val=A*t**e*P
        if jac:
            D=np.where(k>0,(k+m+1)*eval_jacobi(np.maximum(k-1,0),1,m+1,z),0.)
            return A*(np.where(e>0,e*t**np.maximum(0,e-1)*P,0.)+t**e*D)
        return val.sum(axis=1)-rhs
    result=least_squares(fun,np.clip(t,1e-6,1-1e-6),jac=lambda t:fun(t,True),
                         bounds=(1e-8,1-1e-8),max_nfev=maxiter,
                         gtol=1e-13,ftol=1e-13,xtol=1e-13)
    err=float(max(abs(result.fun)))
    if err>1e-12:
        return None,err
    return result.x,err


def layout_generator(q, max_n, rng, deadline):
    # Small low-order layouts and larger higher-order layouts are exhaustive
    # within the radius/unknown screening above. Very large partition spaces
    # are sampled by the independent random layout stream.
    for n in range(4,max_n+1):
        c=n%2
        for order in range(2,q+4,2):
            if (n-c)%order or (n-c)//order>32:
                continue
            for pp in partitions((n-c)//order):
                if time.monotonic()>deadline:
                    return
                s=tuple(order*k for k in pp)
                if math.gcd(*s)!=order:
                    continue
                r=rows(q,np.array(s))
                if admissible(q,len(s),r):
                    yield s,c


def random_layouts(q, max_n, rng, count, deadline):
    for _ in range(count):
        if time.monotonic()>deadline:
            return
        d=int(rng.choice([2,4,6,8,10,12]))
        lo=max(2,(q//2)//2+1)
        n=int(rng.integers(max(2,lo),max(lo+1,max_n//d+1)))
        average=int(rng.integers(max(d,q//2),max(d+1,q+3)))
        s=np.maximum(1,np.round(rng.lognormal(np.log(average/d),.6,n)).astype(int))*d
        c=int(rng.integers(2))
        if sum(s)+c>max_n:
            continue
        s=tuple(sorted(map(int,s)))
        if admissible(q,n,rows(q,np.asarray(s))):
            yield s,c


def expand(sizes, center, phases, t):
    parts=[np.zeros((1,2))] if center else []
    for m,phase,r in zip(sizes,phases,np.sqrt(t)):
        a=(2*np.pi*np.arange(m)+phase*np.pi)/m
        parts.append(r*np.column_stack((np.cos(a),np.sin(a))))
    return np.vstack(parts)


def regular_after_merge(x):
    # Coincident radii are permitted only when their polygon union is
    # itself one regular polygon, not an arbitrary union of angles.
    r=np.linalg.norm(x,axis=1)
    used=np.zeros(len(r),bool)
    for i, t in enumerate(r):
        if used[i]:
            continue
        same=abs(r-t)<1e-8
        used |= same
        if t<1e-7:
            if same.sum()!=1:
                return False
            continue
        a=np.sort(np.arctan2(x[same,1],x[same,0]))
        if max(abs(np.diff(np.r_[a,a[0]+2*np.pi])-2*np.pi/len(a)))>1e-7:
            return False
    return True


def radial_layouts(q, max_n, deadline):
    m=2*(q//2+1)
    for n in range(4,max_n+1):
        center=n%2
        for nr in range(q//2,max_n//m+1):
            extra=(n-center-nr*m)//2
            if extra<0 or (n-center-nr*m)%2:
                continue
            for pp in partitions(extra):
                if time.monotonic()>deadline:
                    return
                if len(pp)<=nr:
                    yield tuple([m]*(nr-len(pp))+[m+2*k for k in pp]),center


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--max-points",type=int,required=True)
    p.add_argument("--seconds",type=float,default=30)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--layout",type=int,nargs="+")
    p.add_argument("--center",action="store_true")
    p.add_argument("--phases",type=int,nargs="+")
    p.add_argument("--start-t",type=float,nargs="+")
    p.add_argument("--radial-only",action="store_true",help="try counts above degree, eliminating all angular equations")
    args=p.parse_args()
    rng=np.random.default_rng(args.seed)
    end=time.monotonic()+args.seconds
    q=args.degree
    seen=set()
    best_n=args.max_points+1
    best_err=math.inf
    trials=0
    args.out.mkdir(parents=True,exist_ok=True)
    import itertools
    layouts=([(tuple(args.layout),int(args.center))] if args.layout is not None else
             (radial_layouts(q,args.max_points,end) if args.radial_only else itertools.chain(radial_layouts(q,args.max_points,end),random_layouts(q,args.max_points,rng,250,end),layout_generator(q,args.max_points,rng,end),
                             random_layouts(q,args.max_points,rng,100000,end))))
    for sizes,center in layouts:
        if time.monotonic()>end:
            break
        n=sum(sizes)+center
        if n>best_n or (sizes,center) in seen:
            continue
        seen.add((sizes,center))
        sizes_arr=np.asarray(sizes)
        nr=len(sizes)
        patterns=[np.arange(nr)%2,np.zeros(nr,dtype=int)]
        if nr<=7:
            patterns.extend(np.asarray(b) for b in itertools.product((0,1),repeat=nr))
        else:
            patterns.extend(rng.integers(2,size=nr) for _ in range(10))
        if args.phases is not None:
            patterns=[np.asarray(args.phases)]
        for phase in patterns:
            if time.monotonic()>end:
                break
            for trial in range(2):
                order=np.arange(nr) if trial==0 else rng.permutation(nr)
                u=(center+np.cumsum(sizes_arr[order])-sizes_arr[order]/2)/n
                t=np.empty(nr)
                t[order]=u
                if trial:
                    t=np.clip(t+rng.normal(0,.1,nr),.001,.999)
                if args.start_t is not None:
                    t=np.asarray(args.start_t)
                result,err=fit(q,sizes_arr,center,phase,t,120)
                trials+=1
                if err<best_err:
                    best_err=err
                    print("best",q,n,sizes,center,"err",err,flush=True)
                if result is None:
                    continue
                x=expand(sizes,center,phase,result)
                w=np.full(len(x),np.pi/len(x))
                sep=pdist(x).min()
                margin=atlas.margin("disk",x)
                if sep<1e-5 or margin<=1e-7 or not regular_after_merge(x):
                    continue
                residual=atlas.moment_residual("disk",q,x,w)
                rule=dict(id=f"CA-B2-{q:02d}-{n}-PI-EQW",domain="disk",dimension=2,degree=q,
                          points=n,quality="PI",family="equal_weights",origin="found",status="proposed",
                          author="Cubature Atlas numerical search",
                          method=f"Mixed regular concentric polygons {sizes} with half-step phase flags {tuple(map(int,phase))}; center {center}. Fixed equal node weights and orthogonal Zernike equations.",
                          reproduce=dict(script="code/disk_mixed_regular_rings.py",seed=args.seed,
                            command=shlex.join(["python","code/disk_mixed_regular_rings.py","--degree",str(q),"--max-points",str(n),
                            "--seed",str(args.seed),"--seconds",str(args.seconds),"--layout",*map(str,sizes),
                            *(["--center"] if center else []),"--phases",*map(str,phase),"--start-t",*map(str,t),"--out","results"])),
                          nodes=x.tolist(),weights=w.tolist())
                if residual>atlas.RES_TOL or not best_symmetric_rule(rule):
                    continue
                rule["symmetry"]=rule_symmetry_key(rule)
                print("FOUND",q,n,sizes,center,rule["symmetry"],"res",residual,"sep",sep,"margin",margin,flush=True)
                write_rule(args.out/(rule["id"]+".json"),rule)
                best_n=n-1
                break
            if best_n<n:
                break
    print("summary",q,"layouts",len(seen),"trials",trials,"best norm",best_err,flush=True)


if __name__=="__main__":
    main()
