"""Warm antipodal lifting and deletion for equal-weight Gaussian cubature."""
import argparse
import shlex
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from gaussian_search import System, atlas, validated, load_rule, write_rule
from gaussian_equal_row_newton import fit, resize, replay_seeds

def representatives(X):
    """Take a single representative of each pair if already antipodal."""
    X = np.asarray(X)
    dist, pair = cKDTree(X).query(-X)
    if np.max(dist) < 1e-10:
        return X[np.arange(len(X)) < pair]
    return X.copy()

def spread(s, X, residual, end, rng):
    """Move near partners in different directions without breaking antipodality."""
    best = cKDTree(X).query(X, k=2)[0][:, 1].min()
    while time.monotonic() < end and best < .003:
        dist = cKDTree(X).query(X, k=2)[0][: s.free, 1]
        scale = np.clip(.02 - dist, 0, .02)
        trial = X[: s.free] + rng.normal(0, 1, (s.free, s.d)) * scale[:, None] * rng.uniform(.25, 1.5)
        x, r = fit(s, trial, min(end, time.monotonic() + 3))
        sep = cKDTree(x).query(x, k=2)[0][:, 1].min()
        if r < 5e-13 and sep > best:
            X, residual, best = x, r, sep
            print("spread", s.n, residual, best, flush=True)
    return X, residual, best

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--counts", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--fit-seconds", type=float, default=14)
    parser.add_argument("--spread-seconds", type=float, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    src = load_rule(args.source)
    dom, d = src["domain"], src["dimension"]
    q = args.degree
    rng = np.random.default_rng(args.seed)
    X = representatives(src["nodes"])
    previous_degree = src["degree"]
    deadline = time.monotonic() + args.seconds
    cap = np.inf
    args.out.mkdir(parents=True, exist_ok=True)
    for n in args.counts:
        if n >= cap or time.monotonic() > deadline:
            continue
        x = resize(X.copy(), n // 2, rng)
        if previous_degree < q:
            lower = System(d, previous_degree, n, True, "equal_weights")
            x, residual = fit(lower, x, min(deadline, time.monotonic() + args.fit_seconds / 4))
            x = x[: n // 2]
            print("warm", n, residual, flush=True)
        s = System(d, q, n, True, "equal_weights")
        x, residual = fit(s, x, min(deadline, time.monotonic() + args.fit_seconds))
        sep = cKDTree(x).query(x, k=2)[0][:, 1].min()
        print("target", n, residual, sep, flush=True)
        if residual < 5e-13 and args.spread_seconds:
            x, residual, sep = spread(s, x, residual, min(deadline, time.monotonic() + args.spread_seconds), rng)
        w = np.full(n, 1 / n)
        if residual > 5e-13 or sep < 1e-4 or validated(dom, q, x, w, "PI", "equal_weights") is None:
            continue
        rid = f"CA-E{d}-{q:02d}-{n}-PI-EQW"
        cmd = shlex.join([
            "python", "code/gaussian_equal_central_lift.py", "--source", str(args.source),
            "--degree", str(q), "--counts", *map(str, args.counts), "--seed", str(args.seed),
            "--seconds", str(args.seconds), "--fit-seconds", str(args.fit_seconds),
            "--spread-seconds", str(args.spread_seconds), "--out", str(args.out)
        ])
        old = src.get("reproduce", {})
        rec = dict(
            id=rid, family="equal_weights", domain=dom, dimension=d, degree=q, points=n,
            quality="PI", nodes=x.tolist(), weights=(w * atlas.VOL[dom]).tolist(),
            status="proposed", origin="found", author="Cubature Atlas numerical search",
            method="Antipodal equal-weight Gaussian degree lifting and pair deletion using the even invariant Hermite Gram system. " + src["method"],
            reproduce=dict(script="code/gaussian_equal_central_lift.py",
                           seed=replay_seeds(old.get("seed"), args.seed),
                           command=old.get("command", "") + " && " + cmd)
        )
        write_rule(args.out / (rid + ".json"), rec)
        print("FOUND", rid, flush=True)
        X = x[: n // 2]
        cap = n
        previous_degree = q

if __name__ == "__main__":
    main()
