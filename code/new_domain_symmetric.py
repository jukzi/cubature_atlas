"""Sparse positive orbit starts for axial volumes and 4D round bodies.

Each candidate is a complete weighted orbit of the required finite group.
Solve the invariant moment system for positive masses with varied costs,
then keep the smallest actual point count. This is a fallback search, not
a claim of minimum point count or a tensor-product formula.
"""
import argparse
import itertools
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_atlas as atlas
from rule_io import write_rule
from atlas_symmetry import domain_maps
from interpolatory_search import sample
from search_memory import dense_element_budget

DOMAINS = ("cylinder","cone","hyperball","sphere3")


def group(domain):
    if domain in ("cylinder","cone"):
        # D2 about the z axis; cylinder also admits the horizontal reflection.
        return np.array([np.diag(s) for s in itertools.product((-1.,1.),(-1.,1.),(-1.,1.) if domain=="cylinder" else (1.,))])
    return np.array(domain_maps(domain))


def representative_starts(domain,n,rng):
    # Include fixed subspaces and repeated-coordinate orbits, so small
    # layouts do not need a large generic signed-permutation orbit.
    if domain in ("cone","cylinder"):
        z = np.linspace(.05,.95,max(5,n+2))
        if domain=="cylinder":
            z = np.r_[0,z]
        p = [np.array([0.,0.,0. if domain=="cylinder" else .75])]
        for height in z:
            r = height if domain=="cone" else 1.
            for u in rng.uniform(.03,.97,max(6,n+3)):
                p.extend([np.array([r*u,0.,height]),np.array([0.,r*u,height]),np.array([r*u/np.sqrt(2),r*u/np.sqrt(2),height])])
        p.extend(sample(domain,max(35,5*n*n),rng))
        return p
    surface = domain=="sphere3"
    p = [] if surface else [np.zeros(4)]
    for k in range(1,5):
        for parts in itertools.product(range(1,k+1),repeat=k):
            if tuple(sorted(parts))!=parts or set(parts)!=set(range(1,max(parts)+1)):
                continue
            for _ in range(max(5,n+2)):
                vals = np.sort(rng.uniform(.1,1,max(parts)))
                x = np.r_[[vals[a-1] for a in parts],np.zeros(4-k)]
                r = 1. if surface else rng.uniform(.05,.99)
                p.append(x*r/np.linalg.norm(x))
    return p


def search(domain,n,seed,tries,seconds,cap):
    rng = np.random.default_rng(seed)
    stop = time.monotonic()+seconds
    from add_interpolation import space_dimension
    if space_dimension(domain,n)*max(80,5*n*n)>dense_element_budget():
        return None
    exps,targets = atlas.monomials(domain,n)
    # Group invariants: sign reflections kill odd exponents; signed
    # permutations also identify sorted exponents.
    d = atlas.DIM[domain]
    keep = (exps[:,:2]%2==0).all(axis=1)
    if domain!="cone":
        keep &= (exps%2==0).all(axis=1)
    if d==4:
        keep &= (exps[:,:-1]>=exps[:,1:]).all(axis=1)
    E = exps[keep]
    b = targets[keep]/atlas.VOL[domain]
    norms = np.maximum(abs(b),1e-10)
    b = b/norms
    maps = group(domain)
    best = None
    for _ in range(tries):
        if time.monotonic()>=stop:
            break
        starts = representative_starts(domain,n,rng)
        if len(starts)*len(E)*max(1,len(maps))>dense_element_budget():
            break
        orbits = [np.unique(np.round(maps@x,15),axis=0) for x in starts]
        if domain=="sphere3":
            # Round to identify coincident images only; normalize the exact
            # same radius for every image of the orbit.
            orbits = [q/np.linalg.norm(q[0]) for q in orbits]
        sizes = np.array([len(q) for q in orbits])
        use = sizes<=cap
        orbits = [q for q,k in zip(orbits,use) if k]
        sizes = sizes[use]
        if not len(orbits):
            continue
        A = np.column_stack([np.prod(q[None,:,:]**E[:,None,:],axis=2).mean(axis=1)/norms for q in orbits])
        for _ in range(4):
            remaining = stop-time.monotonic()
            if remaining<=0:
                break
            result = linprog(sizes*rng.uniform(.7,1.3,len(sizes)),A_eq=A,b_eq=b,bounds=(0,None),method="highs",
                             options={"time_limit":remaining,"primal_feasibility_tolerance":1e-10,"dual_feasibility_tolerance":1e-10})
            if not result.success:
                continue
            idx = np.flatnonzero(result.x>1e-11)
            if sizes[idx].sum()>cap or (best is not None and sizes[idx].sum()>=len(best[1])):
                continue
            B = A[:,idx]
            w = result.x[idx]
            w += np.linalg.lstsq(B,b-B@w,rcond=None)[0]
            if min(w)<=0 or np.max(abs(B@w-b))>1e-11:
                continue
            X = np.vstack([orbits[i] for i in idx])
            W = np.concatenate([np.full(len(orbits[i]),atlas.VOL[domain]*v/len(orbits[i])) for i,v in zip(idx,w)])
            if len(np.unique(X,axis=0))!=len(X) or atlas.margin(domain,X)<-atlas.INSIDE_TOL:
                continue
            if atlas.moment_residual(domain,n,X,W)>atlas.RES_TOL:
                continue
            best = X,W
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=DOMAINS,required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--tries",type=int,default=4)
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--max-points",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    result = search(a.domain,a.degree,a.seed,a.tries,a.seconds,a.max_points)
    if result is None:
        return
    X,W = result
    rid = f"CA-{atlas.SYM[a.domain]}-{a.degree:02d}-{len(W)}-PI-MSYM"
    record = dict(id=rid,domain=a.domain,family="minimal_fully_symmetric",dimension=atlas.DIM[a.domain],degree=a.degree,
                  points=len(W),quality="PI",origin="found",status="proposed",author="Cubature Atlas numerical search",
                  method="Sparse positive invariant-moment fit on complete symmetry orbits, smallest valid candidate across varied orbit starts.",
                  reproduce=dict(script="code/new_domain_symmetric.py",seed=a.seed,command=f"python code/new_domain_symmetric.py --domain {a.domain} --degree {a.degree} --seed {a.seed} --tries {a.tries} --seconds {a.seconds} --max-points {a.max_points} --out results"),
                  nodes=X.tolist(),weights=W.tolist())
    a.out.mkdir(parents=True,exist_ok=True)
    write_rule(a.out/(rid+".json"),record)
    print(rid)


if __name__=="__main__":
    main()
