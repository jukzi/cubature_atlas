"""Find positive complete-polynomial interpolatory cubature rules.

Select a basic feasible moment representation on a random interior mesh,
then integrate the unique Lagrange interpolant on the selected nodes.
The square evaluation matrix must be full rank and the weights positive.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import add_interpolation as interp
import build_atlas as atlas
from rule_io import write_rule

DOMAINS = ("torus","shell","cylinder","cone","sphere3","hyperball","pyramid","prism")


def sample(domain,N,rng):
    if domain=="torus":
        u = rng.uniform(0,2*np.pi,N)
        v = rng.uniform(0,2*np.pi,N)
        rho = 2+np.cos(v)
        return np.c_[rho*np.cos(u),rho*np.sin(u),np.sin(v)]
    if domain in ("shell","sphere3","hyperball"):
        d = atlas.DIM[domain]
        X = rng.normal(size=(N,d))
        X /= np.linalg.norm(X,axis=1)[:,None]
        if domain=="shell":
            X *= (.5**3+(1-.5**3)*rng.random(N))[:,None]**(1/3)
        elif domain=="hyperball":
            X *= rng.random(N)[:,None]**.25
        return X
    if domain=="prism":
        xy = rng.random((N,2))
        xy[xy.sum(axis=1)>1] = 1-xy[xy.sum(axis=1)>1]
        return np.c_[xy, rng.uniform(-1,1,N)]
    if domain=="pyramid":
        z = 1-rng.random(N)**(1/3)
        return np.c_[rng.uniform(-1,1,(N,2))*(1-z[:,None]),z]
    theta = rng.uniform(0,2*np.pi,N)
    r = np.sqrt(rng.random(N))
    z = rng.uniform(-1,1,N) if domain=="cylinder" else rng.random(N)**(1/3)
    if domain=="cone":
        r *= z
    return np.c_[r*np.cos(theta),r*np.sin(theta),z]


def search(domain,degree,seed=42,tries=12,seconds=60):
    M = interp.space_dimension(domain,degree)
    budget = interp.memory_budget()
    count = max(80,10*M)
    if budget is not None and 8*(5*count*M+4*M*M)>budget:
        return None
    rng = np.random.default_rng(seed)
    best = None
    deadline = time.monotonic()+seconds
    vol = atlas.VOL[domain]
    for j in range(tries):
        if time.monotonic()>=deadline:
            break
        if domain == "torus":
            p = rng.uniform(0, 2*np.pi, (count, 2))
            u, v = p.T
            rho = 2+np.cos(v)
            X = np.c_[rho*np.cos(u), rho*np.sin(u), np.sin(v)]
            A, rhs = interp.torus_basis(degree, p)
        else:
            X = sample(domain,count,rng)
            A = interp.evaluation_matrix(domain,degree,X).T
            rhs = np.zeros(M)
            rhs[0] = A[0,0]
        # Random objective yields different positive basic feasible systems.
        # The weights are normalized to unit total mass while solving.
        fit = linprog(rng.random(count),A_eq=A,b_eq=rhs,bounds=(0,None),method="highs",
                      options={"primal_feasibility_tolerance":1e-10,"dual_feasibility_tolerance":1e-10})
        if not fit.success:
            continue
        idx = np.flatnonzero(fit.x>1e-13)
        if len(idx)!=M:
            continue
        B = A[:,idx]
        sv = np.linalg.svd(B,compute_uv=False)
        if sv[-1]<=M*np.finfo(float).eps*sv[0]:
            continue
        weights = vol*np.linalg.solve(B,rhs)
        if np.min(weights)<=vol*1e-9/M:
            continue
        x = X[idx]
        error = atlas.moment_residual(domain,degree,x,weights)
        if error>atlas.RES_TOL or atlas.margin(domain,x)<-atlas.INSIDE_TOL:
            continue
        # The exact node count is forced by unisolvence. Prefer smaller
        # condition number; reserve the selection of weights to this space.
        cond = float(sv[0]/sv[-1])
        if best is None or cond<best[0]:
            best = cond,x,weights
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=DOMAINS,required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--tries",type=int,default=12)
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = search(args.domain,args.degree,args.seed,args.tries,args.seconds)
    if result is None:
        print("No positive unisolvent solution found.")
        return
    cond,X,W = result
    if args.domain == "torus":
        cond = interp.interpolation_metrics(args.domain, X, interp.memory_budget())["condition"]
    n = args.degree
    dom = args.domain
    rid = f"CA-{atlas.SYM[dom]}-{n:02d}-{len(W)}-PI-INTP"
    record = dict(id=rid,family="interpolation",domain=dom,dimension=atlas.DIM[dom],
                  degree=n,points=len(W),quality="PI",status="proposed",origin="found",
                  symmetry=atlas.rule_symmetry_key(dict(domain=dom,nodes=X,weights=W)),
                  author="Cubature Atlas numerical search",
                  method="Positive basic feasible polynomial moment representation on an interior mesh; exact square unisolvent Lagrange system with independently checked positive weights.",
                  reproduce=dict(script="code/interpolatory_search.py",seed=args.seed,
                                 command=f"python code/interpolatory_search.py --domain {dom} --degree {n} --seed {args.seed} --tries {args.tries} --seconds {args.seconds} --out results"),
                  interpolation=dict(degree=n,condition=cond),nodes=X.tolist(),weights=W.tolist())
    args.out.mkdir(parents=True,exist_ok=True)
    write_rule(args.out/(rid+".json"),record)
    print(rid,cond)


if __name__=="__main__":
    main()
