"""Warm full-D4 fixed-density pyramid fits with added orbit degrees of freedom."""
import argparse
from pathlib import Path
import shlex
import time
import numpy as np
from scipy.spatial import cKDTree
import pyramid_fixed_orbit_refit as base
from rule_io import load_rule,write_rule


def enrich(rows,target,rng):
    rows = rows.copy()
    # Candidate collapsed coordinates follow the angular measure; choose the
    # most isolated new point from a batch to seed a complete generic orbit.
    while sum(len(base.expand(r[None,:])[1]) for r in rows) < target:
        uv = rng.random((300,3))
        ab = np.sort(np.sin(np.pi*uv[:,:2]/2),axis=1)
        z = uv[:,2]**2
        pool = np.c_[ab,z,np.ones(len(z))]
        # Distances in angular rather than compressed physical coordinates.
        def angles(a):
            return np.c_[np.arcsin(a[:,:2]),np.sqrt(a[:,2])]
        d = cKDTree(angles(rows)).query(angles(pool),k=1)[0]
        k = d.argmax()
        rows = np.vstack([rows,pool[k]])
    return rows

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--from-rule",type=Path,required=True)
    a.add_argument("--degree",type=int,required=True)
    a.add_argument("--target",type=int,required=True)
    a.add_argument("--seconds",type=float,default=120)
    a.add_argument("--seed",type=int,default=42)
    a.add_argument("--out",type=Path,required=True)
    p=a.parse_args()
    src=load_rule(p.from_rule)
    rng=np.random.default_rng(p.seed)
    S=base.System(p.degree)
    original=base.orbits(np.array(src["nodes"]),np.array(src["weights"]))
    end=time.monotonic()+p.seconds
    candidate=None
    for extra in (0,16,32):
        rows=enrich(original,p.target+extra,rng)
        print("starting",len(base.expand(rows)[1]),"equations",S.K,flush=True)
        candidate=base.fit(S,rows,"TW",min(end,time.monotonic()+28),maxeval=350,positive_gap=True)
        if candidate is not None or time.monotonic()>=end:
            break
    if candidate is None:
        return
    rows,X,W=candidate
    def save(X,W):
        rid=f"CA-P3-{p.degree:02d}-{len(W)}-PI-TW"
        old=src.get("reproduce",{})
        cmd=shlex.join(["python","code/pyramid_density_warm_start.py","--from-rule",str(p.from_rule),"--degree",str(p.degree),"--target",str(p.target),"--seconds",str(p.seconds),"--seed",str(p.seed),"--out",str(p.out)])
        r=dict(id=rid,domain="pyramid",dimension=3,degree=p.degree,points=len(W),family="theoretical_weights",quality="PI",origin="found",status="proposed",method="Warm D4 fixed-density fit with new separated generic orbits and deletion; "+src.get("method",""),reproduce=dict(script="code/pyramid_density_warm_start.py",seed=old.get("seed",p.seed),command=old.get("command","")+" && "+cmd),nodes=X.tolist(),weights=W.tolist())
        p.out.mkdir(parents=True,exist_ok=True)
        write_rule(p.out/(rid+".json"),r)
        print("accepted",rid,flush=True)
    save(X,W)
    while time.monotonic()<end:
        accepted=False
        for i in np.argsort(rows[:,3])[:8]:
            trial=base.fit(S,np.delete(rows,i,axis=0),"TW",min(end,time.monotonic()+15),maxeval=250,positive_gap=True)
            if trial is not None:
                rows,X,W=trial
                save(X,W)
                accepted=True
                break
        if not accepted:
            break
if __name__=="__main__":
    main()
