"""Warm one-point deletions on the disk, with all Zernike moments."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import shlex
import time

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist, squareform
from scipy.special import expit
from disk_cyclic_reduce import moments, ROOT, load_rule, write_rule, atlas
from search_memory import dense_element_budget


def evaluate(rows, p):
    r = expit(p[:, 0])
    w = np.exp(p[:, 2])
    f, j = moments(rows, np.r_[r, p[:, 1], w])
    n = len(r)
    j[:, :n] *= r * (1-r)
    j[:, 2*n:] *= w
    return f, j.reshape(len(f), 3, n).transpose(0, 2, 1).reshape(len(f), -1)


def fit(rows, x, w, until):
    r = np.linalg.norm(x, axis=1)
    r = np.clip(r, 1e-10, 1-1e-10)
    p = np.c_[np.log(r/(1-r)), np.arctan2(x[:, 1], x[:, 0]), np.log(w)]
    f, j = evaluate(rows, p)
    error = f @ f
    damping = 1e-4
    for _ in range(250):
        if error < 1e-25 or time.monotonic() > until:
            break
        scale = 1 / np.maximum(np.linalg.norm(j, axis=0), .005)
        a = j * scale
        hessian = a @ a.T
        diag = np.trace(hessian) / len(hessian)
        for _ in range(10):
            if time.monotonic() >= until:
                break
            try:
                step = -scale * (a.T @ cho_solve(cho_factor(hessian + damping*diag*np.eye(len(f))), f))
            except np.linalg.LinAlgError:
                damping *= 5
                continue
            q = p + step.reshape(p.shape) * min(1., .75/max(.75, np.max(abs(step))))
            fq, jq = evaluate(rows, q)
            trial = fq @ fq
            if np.isfinite(trial) and trial < error:
                p, f, j, error = q, fq, jq, trial
                damping = max(1e-14, damping/4)
                break
            damping *= 5
        else:
            break
    r = expit(p[:, 0])
    x = r[:, None] * np.c_[np.cos(p[:, 1]), np.sin(p[:, 1])]
    return x, np.exp(p[:, 2]), math.sqrt(error)


def search(args):
    source = load_rule(args.source)
    raw = args.source.read_bytes()
    source_sha = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if source["domain"] != "disk" or source["quality"] != "PI" or source["degree"] < args.degree:
        raise ValueError("source must be an interior PI disk rule of sufficient degree")
    x = np.asarray(source["nodes"], float)
    w = np.asarray(source["weights"], float)/math.pi
    equations = math.comb(args.degree+2, 2)
    if equations*max(3*len(x), equations) > dense_element_budget(copies=12):
        raise ValueError("dense search exceeds available RAM")
    rows = np.array([(l,m,s) for l in range(args.degree+1) for m in range(l%2,l+1,2)
                     for s in range(1+(m!=0))], dtype=np.int64)
    deadline = time.monotonic()+args.seconds
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    prior = source.get("reproduce", {})
    old_seed = prior.get("seed")
    seeds = (old_seed if isinstance(old_seed, list) else [old_seed]) + [args.seed] if old_seed is not None else args.seed
    path = args.source.resolve()
    source_path = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    command = shlex.join(["python","code/disk_pi_warm_reduce.py",
                         "--degree",str(args.degree),"--source",source_path,
                         "--seed",str(args.seed),"--seconds",str(args.seconds),"--out","DIR"])
    if prior.get("command"):
        command = prior["command"] + " && " + command
    accepted = [len(w)]
    while time.monotonic()<deadline and 3*(len(w)-1)>=equations:
        dist = squareform(pdist(x))
        np.fill_diagonal(dist, np.inf)
        near = dist.min(1)
        order = list(dict.fromkeys([*np.argsort(w*near)[:8],*np.argsort(w)[:8],
                                    *np.argsort(near)[:8],*rng.permutation(len(w))]))
        found = False
        for i in order:
            if time.monotonic()>=deadline:
                break
            j = dist[i].argmin()
            xx = x.copy()
            ww = w.copy()
            xx[j] = (w[i]*x[i]+w[j]*x[j])/(w[i]+w[j])
            ww[j] += ww[i]
            xx = np.delete(xx,i,0)
            ww = np.delete(ww,i)
            a,b,e = fit(rows,xx,ww,min(deadline,time.monotonic()+12))
            print(args.degree,len(a),int(i),e,flush=True)
            if (e<1e-12 and b.min()>1e-8 and np.max(np.linalg.norm(a,axis=1))<1-1e-8
                    and pdist(a).min()>1e-5 and atlas.moment_residual("disk",args.degree,a,b*math.pi)<atlas.RES_TOL):
                x,w = a,b
                found = True
                accepted.append(len(w))
                rid = f"CA-B2-{args.degree:02d}-{len(w)}-PI-MPC"
                method = (f"All real Zernike moments, analytic derivatives; warm unrestricted one-node deletion "
                          f"from {source['id']} (git blob {source_sha}), accepted counts {accepted}; "
                          "weighted nearest-neighbor centroid merge, damped Gauss-Newton in logistic radius "
                          "and positive log-mass variables. " + source.get("method",""))
                rule = dict(id=rid,family="minimal_pointcount_for_degree_n_PI",domain="disk",dimension=2,
                            degree=args.degree,points=len(w),quality="PI",origin="found",
                            author="OpenAI Codex (AI-assisted)",status="proposed",method=method,
                            reproduce=dict(script="code/disk_pi_warm_reduce.py",seed=seeds,command=command),
                            nodes=x.tolist(),weights=(w*math.pi).tolist())
                tmp = args.out/(rid+".tmp")
                write_rule(tmp,rule)
                tmp.replace(args.out/(rid+".json"))
                print("ACCEPTED",rid,flush=True)
                break
        if not found:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=173)
    parser.add_argument("--seconds",type=float,default=180)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.degree < 1 or args.seconds <= 0:
        parser.error("positive degree and seconds required")
    search(args)


if __name__=="__main__":
    main()
