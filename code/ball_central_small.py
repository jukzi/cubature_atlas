"""Small centrally symmetric ball rules (pairs +-x, optional centre node) by Gauss-Newton from random starts.

    python code/ball_central_small.py --degree 4 --pairs 5 --centre --seeds 200
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ball_central_search as bc


def resid(sm, X, v, v0, jac=True):
    d = sm.deg
    n = len(X)
    Px, Dx = bc.leg_eval(X[:, 0], d)
    Py, Dy = bc.leg_eval(X[:, 1], d)
    Pz, Dz = bc.leg_eval(X[:, 2], d)
    F = Px[sm.ia] * Py[sm.ib] * Pz[sm.ic]
    w = v * v
    c0 = Px[sm.ia, 0] * Py[sm.ib, 0] * Pz[sm.ic, 0]
    r = 2 * (F @ w) + c0 * v0 * v0 - sm.t
    if not jac:
        return r
    J = np.empty((len(r), 4 * n + 1))
    for c, dF in enumerate((Dx[sm.ia] * Py[sm.ib] * Pz[sm.ic], Px[sm.ia] * Dy[sm.ib] * Pz[sm.ic], Px[sm.ia] * Py[sm.ib] * Dz[sm.ic])):
        J[:, c * n:(c + 1) * n] = 2 * dF * w
    J[:, 3 * n:4 * n] = 2 * F * (2 * v)
    J[:, 4 * n] = c0 * 2 * v0
    return r, J


def solve(sm, X, v, v0, iters=300):
    n = len(X)
    r, J = resid(sm, X, v, v0)
    f = float(r @ r)
    lam = 1e-3
    for it in range(iters):
        H = J.T @ J
        g = J.T @ r
        dg = np.maximum(np.diag(H), 1e-12)
        while True:
            try:
                st = -np.linalg.solve(H + lam * np.diag(dg), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            Xn = X + st[:3 * n].reshape(3, n).T
            Xn = Xn / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1.0)
            vn, v0n = v + st[3 * n:4 * n], v0 + st[4 * n]
            rn = resid(sm, Xn, vn, v0n, False)
            fn = float(rn @ rn)
            if fn < f:
                X, v, v0, f = Xn, vn, v0n, fn
                lam = max(lam / 4, 1e-12)
                break
            lam *= 6
            if lam > 1e9:
                return X, v, v0, f
        r, J = resid(sm, X, v, v0)
        if math.sqrt(f) < 1e-13:
            break
    return X, v, v0, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--pairs", type=int, required=True)
    ap.add_argument("--centre", action="store_true")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--out", default="/tmp/small")
    a = ap.parse_args()
    deg = a.degree
    sm = bc.System(deg - 1 if deg % 2 else deg)
    N = 2 * a.pairs + (1 if a.centre else 0)
    print("equations", len(sm.B), "nodes", N, "unknowns", 4 * a.pairs + 1, flush=True)
    best = 1
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        u = rng.normal(size=(a.pairs, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        X = u * (rng.random(a.pairs) ** (1 / 3))[:, None]
        v = np.full(a.pairs, math.sqrt(1.0 / N))
        v0 = math.sqrt(1.0 / N) if a.centre else 0.0
        X, v, v0, f = solve(sm, X, v, v0, a.iters)
        best = min(best, math.sqrt(f))
        if math.sqrt(f) < 1e-11:
            print("FOUND seed", seed, "nodes", N, "wmin", min((v * v).min(), v0 * v0 if a.centre else 1), flush=True)
            Path(a.out).mkdir(exist_ok=True, parents=True)
            P = np.vstack([X, -X] + ([np.zeros((1, 3))] if a.centre else []))
            w = np.concatenate([v * v, v * v] + ([[v0 * v0]] if a.centre else []))
            import json
            Path(a.out, "ball_%d_%d_s%d.json" % (deg, N, seed)).write_text(json.dumps({"degree": deg, "nodes": [list(map(float, p)) + [float(q * bc.VOLUME)] for p, q in zip(P, w)]}))
            return
    print("no solution, best %.2e" % best)


if __name__ == "__main__":
    main()
