"""Positive Hermite interpolation by elimination of rotated compact exact supports."""
import argparse
import math
from pathlib import Path
import shlex
import time
import numpy as np
from scipy.linalg import qr, solve
from scipy.linalg.blas import dger
from gaussian_search import atlas, load_rule, write_rule
from gaussian_equal_row_newton import replay_seeds
import add_interpolation as interp

def pool(src, copies, rng):
    X = np.array(src["nodes"])
    W = np.array(src["weights"]) / atlas.VOL[src["domain"]]
    pts = []
    masses = []
    for _ in range(copies):
        Q, _ = np.linalg.qr(rng.normal(size=(X.shape[1], X.shape[1])))
        pts.append(X @ Q)
        masses.append(W / copies)
    x, inv = np.unique(np.concatenate(pts), axis=0, return_inverse=True)
    return x, np.bincount(inv, weights=np.concatenate(masses))

def reduce(A, mass, rng):
    M, N = A.shape
    scale = np.maximum(1, np.max(np.abs(A), axis=0))
    V = np.asfortranarray(A / scale)
    R, piv = qr(V, pivoting=True, mode="r")
    print("rank diagonal", abs(R[M-1,M-1]), flush=True)
    if abs(R[M-1,M-1]) < 1e-14:
        return None
    del R
    ids, rest = piv[:M].copy(), piv[M:].copy()
    rng.shuffle(rest)
    b = mass[ids] * scale[ids]
    c = mass[rest] * scale[rest]
    T = np.asfortranarray(solve(V[:,ids], V[:,rest], check_finite=False))
    del V
    for j in range(len(rest)):
        v = T[:,j].copy()
        ratio = np.divide(b,-v,out=np.full(M,np.inf),where=v < -1e-15)
        k = int(np.argmin(ratio))
        step = min(c[j],ratio[k])
        if step < -1e-10:
            return None
        b += step*v
        if step == c[j]:
            continue
        b[k] = c[j]-step
        ids[k] = rest[j]
        if j+1<len(rest):
            z = T[k,j+1:].copy()/v[k]
            T[:,j+1:] = dger(-1., v, z, a=T[:,j+1:], overwrite_a=1)
            T[k,j+1:] = z
    return ids

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--copies", type=int, default=6)
    p.add_argument("--seed", type=int, default=2310)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    src = load_rule(a.source)
    dom, d, q = src["domain"], src["dimension"], a.degree
    if q < 1 or a.copies < 2 or src["degree"] < q:
        p.error("positive degree, source degree at least target, and at least two rotations required")
    if np.min(src["weights"]) <= 0:
        p.error("source must have positive weights")
    rng = np.random.default_rng(a.seed)
    X, mass = pool(src, a.copies, rng)
    M = math.comb(q+d,d)
    print("pool", len(X), M, flush=True)
    if len(X)<M:
        return
    budget = interp.memory_budget()
    if budget and 8*(3*len(X)*M+2*M*M)>budget:
        print("workspace budget", flush=True)
        return
    A = interp.hermite_basis(dom,q,X).T
    rhs = np.zeros(M)
    rhs[0] = A[0,0]
    print("pool norm", np.max(abs(A@mass-rhs)), flush=True)
    t = time.monotonic()
    ids = reduce(A,mass,rng)
    print("elapsed reduction", time.monotonic()-t, flush=True)
    if ids is None:
        return
    B = A[:,ids]
    w = solve(B,rhs,check_finite=False)*atlas.VOL[dom]
    del A,B
    print("minw", min(w), flush=True)
    if min(w)<=0:
        return
    x = X[ids]
    error = atlas.moment_residual(dom,q,x,w)
    info = interp.interpolation_metrics(dom,x,interp.memory_budget())
    print("stock",error,info,flush=True)
    if info["degree"]!=q or error>atlas.RES_TOL:
        return
    rid = f"CA-E{d}-{q:02d}-{len(w)}-PI-INTP"
    old = src.get("reproduce",{})
    cmd = shlex.join(['python','code/gaussian_interpolation_warm.py','--source',str(a.source),'--degree',str(q),'--copies',str(a.copies),'--seed',str(a.seed),'--out','results'])
    r=dict(id=rid,family="interpolation",domain=dom,dimension=d,degree=q,points=len(w),quality="PI",status="proposed",origin="found",author="Cubature Atlas numerical search",method="Positive support reduction from randomly rotated compact exact Gaussian rules and BLAS rank-one simplex pivots. "+src["method"],reproduce=dict(script="code/gaussian_interpolation_warm.py",seed=replay_seeds(old.get("seed"),a.seed),command=old.get("command","")+" && "+cmd),interpolation=info,nodes=x.tolist(),weights=w.tolist())
    a.out.mkdir(parents=True,exist_ok=True)
    write_rule(a.out/(rid+".json"),r)
    print("FOUND",rid,flush=True)
if __name__=="__main__":
    main()
