"""Find positive unisolvent cubature on Gaussian-weighted Euclidean spaces.

A union of randomly rotated Gauss–Hermite product grids provides feasible
moments in exact arithmetic; extra random points break LP degeneracies.
Solve a basic feasible moment representation in an orthonormal Hermite basis
then solve the selected square system and verify its original moments.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.special import roots_hermite

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import add_interpolation as interp
import build_atlas as atlas
from rule_io import write_rule

DOMAINS = ("plane_gauss", "space_gauss", "hyperspace_gauss")


def pool(d, degree, count, rng):
    """Include exact positive product supports and non-grid random points."""
    order = max(2, (degree+2)//2+1)
    t, _ = roots_hermite(order)
    grid = np.stack(np.meshgrid(*([t]*d), indexing="ij"), axis=-1).reshape(-1,d)
    q, _ = np.linalg.qr(rng.normal(size=(d,d)))
    r, _ = np.linalg.qr(rng.normal(size=(d,d)))
    # An odd-order grid has one common origin. Drop just exact duplicates.
    X = np.unique(np.vstack((grid @ q, grid @ r)), axis=0)
    # Isotropic points on varying radii include tails needed by high moments.
    missing = max(0, count-len(X))
    if missing:
        scale = np.sqrt((degree+d)/d/2)
        X = np.vstack((X, rng.normal(size=(missing,d))*scale))
    return X


def search(domain, degree, target=None, seed=42, tries=12, seconds=60):
    M = interp.space_dimension(domain,degree)
    if target is not None and target != M:
        raise ValueError(f"unisolvent degree {degree} requires exactly {M} nodes")
    d = atlas.DIM[domain]
    order = max(2, (degree+2)//2+1)
    count = max(80, 5*M, 2*order**d)
    budget = interp.memory_budget()
    if budget is not None and 8*(5*count*M+4*M*M) > budget:
        print(f"Gaussian interpolation workspace exceeds available memory for {M} nodes.")
        return None
    rng = np.random.default_rng(seed)
    best = None
    deadline = time.monotonic()+seconds
    vol = atlas.VOL[domain]
    for j in range(tries):
        if time.monotonic() >= deadline:
            break
        X = pool(d,degree,count,rng)
        A = interp.hermite_basis(domain,degree,X).T
        rhs = np.zeros(M)
        rhs[0] = A[0,0]
        # Column scaling helps the LP handle far-out nodes with large Hermite
        # values. Variables are the positive probability masses times scale.
        s = np.maximum(1, np.max(np.abs(A),axis=0))
        fit = linprog(rng.random(len(X))/s,A_eq=A/s,b_eq=rhs,
                      bounds=(0,None),method="highs",
                      options={"primal_feasibility_tolerance":1e-10,
                               "dual_feasibility_tolerance":1e-10,
                               "time_limit":max(.01,deadline-time.monotonic())})
        if not fit.success:
            print("attempt",j,"LP",fit.message,flush=True)
            continue
        idx = np.flatnonzero(fit.x > 0)
        if len(idx) != M:
            print("attempt",j,"support",len(idx),"required",M,flush=True)
            continue
        B = A[:,idx]
        sv = np.linalg.svd(B,compute_uv=False)
        if sv[-1] <= M*np.finfo(float).eps*sv[0]:
            continue
        weights = vol*np.linalg.solve(B,rhs)
        if not np.all(np.isfinite(weights)) or np.min(weights) <= 0:
            continue
        x = X[idx]
        error = atlas.moment_residual(domain,degree,x,weights)
        if not np.isfinite(error) or error > atlas.RES_TOL:
            print("attempt",j,"stock moment residual",error,flush=True)
            continue
        info = interp.interpolation_metrics(domain,x,budget)
        if info["degree"] != degree:
            continue
        print("attempt",j,"condition",info["condition"],"residual",error,flush=True)
        if best is None or info["condition"] < best[0]:
            best = info["condition"],x,weights
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=DOMAINS,required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--target",type=int)
    parser.add_argument("--family",choices=("interpolation",),default="interpolation")
    parser.add_argument("--tries",type=int,default=12)
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    M = interp.space_dimension(args.domain,args.degree)
    if args.degree < 1:
        parser.error("degree must be positive")
    if args.target is not None and args.target != M:
        parser.error(f"exactly {M} nodes required for degree {args.degree}")
    result = search(args.domain,args.degree,args.target,args.seed,args.tries,args.seconds)
    if result is None:
        print("No positive unisolvent solution found.")
        return
    cond,X,W = result
    n = args.degree
    dom = args.domain
    rid = f"CA-{atlas.SYM[dom]}-{n:02d}-{len(W)}-PI-INTP"
    record = dict(id=rid,family="interpolation",domain=dom,dimension=atlas.DIM[dom],
                  degree=n,points=len(W),quality="PI",status="proposed",origin="found",
                  author="Cubature Atlas numerical search",
                  method="Positive basic feasible Hermite moment representation on randomly rotated Gauss–Hermite product supports and isotropic random points, followed by square Lagrange weight solve.",
                  reproduce=dict(script="code/gaussian_interpolation_search.py",seed=args.seed,
                                 command=f"python code/gaussian_interpolation_search.py --domain {dom} --degree {n} --target {M} --family interpolation --seed {args.seed} --tries {args.tries} --seconds {args.seconds} --out results"),
                  interpolation=dict(degree=n,condition=cond),nodes=X.tolist(),weights=W.tolist())
    args.out.mkdir(parents=True,exist_ok=True)
    write_rule(args.out/(rid+".json"),record)
    print(rid,cond)


if __name__=="__main__":
    main()
