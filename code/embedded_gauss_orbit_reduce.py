"""Warm lower-only orbit deletion and fixed high-orbit refitting."""
import argparse, time, shlex
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from gaussian_symmetric_search import starts_from_rule, equations, parameters, invariant_system, layout_points, orbit_size, expand, atlas
from gaussian_equal_row_newton import replay_seeds
from rule_io import write_rule
from embedding import validate
def run(a):
    d=a.dim
    hh,uh,h=starts_from_rule(a.high,d)
    ll,ul,l=starts_from_rule(a.low,d)
    q=h["degree"];dom=h["domain"]
    x=np.array(h["nodes"]);w=np.array(h["weights"]);H=len(x)
    ch=np.split(uh,parameters(hh,d)[1][1:]);cl=np.split(ul,parameters(ll,d)[1][1:])
    rng=np.random.default_rng(a.seed);end=time.monotonic()+a.seconds;cap=a.cap
    a.out.mkdir(parents=True,exist_ok=True)
    eq=equations(d,q-2);best=np.inf
    ntry=0
    while time.monotonic()<end:
        omit=rng.choice(len(ll),size=rng.integers(1,4),replace=False)
        use=[i for i in range(len(ll)) if i not in omit]
        candidates=list(range(len(hh)))
        chosen=[i for i in candidates if hh[i]==()]
        # match dropped low strata to nearby high strata, then random additions.
        for j in omit:
            same=[i for i in candidates if hh[i]==ll[j] and i not in chosen]
            if same:chosen.append(min(same,key=lambda i:np.linalg.norm(ch[i][:-1]-cl[j][:-1])))
        other=[i for i in candidates if i not in chosen]
        chosen+=list(rng.choice(other,size=min(len(other),rng.integers(2,7)),replace=False))
        lay=[hh[i] for i in chosen]+[ll[j] for j in use]
        K=layout_points(d,lay); union=H+sum(orbit_size(d,ll[j]) for j in use)
        if K>=H or union>=cap:continue
        z=np.concatenate([np.r_[ch[i][:-1],ch[i][-1]*.03] for i in chosen]+[cl[j] for j in use])
        c,s=parameters(lay,d)
        free=np.array([v for j,k,start in zip(range(len(lay)),lay,s) for v in range(start,start+len(k)+1) if j>=len(chosen) or v==start+len(k)])
        if len(free)<len(eq):continue
        deadline=min(end,time.monotonic()+2)
        def ev(v,jac=False):
            if time.monotonic()>deadline:raise TimeoutError
            zz=z.copy();zz[free]=v
            r,J=invariant_system(zz,c,s,eq,q-2)
            return J[:,free] if jac else r
        ntry+=1
        try:
            sol=least_squares(ev,z[free],jac=lambda v:ev(v,True),bounds=(1e-14,np.inf),x_scale='jac',max_nfev=300,ftol=1e-13,xtol=1e-13,gtol=1e-13)
        except TimeoutError:continue
        r=np.max(abs(sol.fun));best=min(best,r);print(ntry,K,union,r,flush=True)
        if r>2e-13:continue
        z[free]=sol.x
        y,v=expand(lay,d,z)
        ds,ix=cKDTree(x).query(y);shared=ds<1e-9;y[shared]=x[ix[shared]]
        lo=atlas.moment_residual(dom,q-2,y,v); defect=atlas.moment_residual(dom,q-1,y,v)
        if lo>atlas.RES_TOL or defect<=atlas.RES_TOL or min(v)<1e-9:continue
        rid=f"CA-E{d}-{q:02d}-{H}-PI-EMB"
        old=h.get("reproduce",{})
        cmd=shlex.join(["python","code/embedded_gauss_orbit_reduce.py","--high",str(a.high),"--low",str(a.low),"--dim",str(d),"--seconds",str(a.seconds),"--cap",str(a.cap),"--seed",str(a.seed),"--out","results"])
        rec=dict(id=rid,family="embedded",domain=dom,dimension=d,degree=q,points=H,quality="PI",status="proposed",origin="found",author="Cubature Atlas numerical search",method="Warm lower-only invariant orbit deletion and fixed high-orbit Hermite refitting. "+h.get("method",""),reproduce=dict(script="code/embedded_gauss_orbit_reduce.py",seed=replay_seeds(old.get("seed"),a.seed),command=(old["command"]+" && " if old.get("command") else "")+cmd),nodes=x.tolist(),weights=w.tolist(),embedding=dict(degree=q-2,points=K,weights=sorted([[int(i),float(vv)] for i,vv in zip(ix[shared],v[shared])]),extra_nodes=np.c_[y[~shared],v[~shared]].tolist(),status="found",quality="PI"))
        errs=validate(rec)
        if errs:print(errs,flush=True);continue
        cap=len(x)+sum(~shared)
        write_rule(a.out/(rid+".json"),rec)
        print("FOUND",rid,K,cap,lo,flush=True)
    print("best",best,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--high",type=Path,required=True)
    p.add_argument("--low",type=Path,required=True)
    p.add_argument("--dim",type=int,required=True)
    p.add_argument("--seconds",type=int,default=60)
    p.add_argument("--seed",type=int,default=2601)
    p.add_argument("--cap",type=int,default=650)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
