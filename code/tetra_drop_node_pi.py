"""tetra_drop_node_pi: try to find a PI rule on the tetrahedron with one node less than a given PI rule.

Idea (taken from a pyramid construction: start from a symmetric rule, give up symmetry, drop one node):
a PI rule with N + 1 nodes of degree n on the tetrahedron (0,0,0)(1,0,0)(0,1,0)(0,0,1) usually lies on a family of rules
(4 (N + 1) unknowns, M = dim P_n moment equations).  Inside this family we move towards a rule where one node has weight 0.

Two modes, chosen with --mode:
- continuation (deterministic): for a node k the weight w_k is prescribed as w_k0 (1 - t), t = 0 .. 1 in --steps steps;
  at every step all other unknowns are corrected by damped Gauss-Newton / Levenberg-Marquardt on the moment equations
  plus a penalty row rho * max(0, delta - b) for every node and every barycentric coordinate b (nodes are pushed inside).
  If t = 1 is reached, node k is removed and the rest is polished without penalty.
- random (seeded): uniform random nodes, equal weights, the same LM with penalty (--degree, --points, --starts).
- relocate: every node outside is mirrored into the domain and moved towards the centroid by --alphas, then LM with penalty.
- pull: no node is removed; the start rule (e.g. a PO rule) is only pulled inward by maxmin (see below).
- noise (seeded): node k is removed, its weight goes to its nearest neighbour, every node gets normal noise --noise,
  then the same LM with penalty.  Starting points come from numpy.random.default_rng(seed + start number).
Every node k of the start rule is tried, in the order of increasing weight.
Every solution with positive weights is then pulled inward: SLSQP maximises the smallest barycentric coordinate under all moment
equations (function maxmin); a PO rule becomes PI if this maximum is positive.

A result counts as PI when the orthonormal moment residual is below 1e-13, all weights are positive and every
barycentric coordinate is positive.  Every solution (PI or PO) is written to --out (JSON lines) with seed and command.
Usage: python code/tetra_drop_node_pi.py --rule <rule.json> --mode continuation --out drop.jsonl [--seed 1 --starts 20 --noise 0.02]
Needs numpy and scipy (code/cubature_atlas.py for the orthonormal Dubiner basis)."""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubature_atlas as CA


def bary(X):
    # Barycentric coordinates of the points X (rows x, y, z).
    return np.c_[1.0 - X.sum(1), X]


def penalty(X, delta, rho):
    # Penalty rows rho * max(0, delta - b) and their derivative with respect to the coordinates.
    B = bary(X)
    viol = np.maximum(0.0, delta - B)
    rows = rho * viol.ravel()
    N = len(X)
    J = np.zeros((4 * N, 3 * N))
    for i in range(N):
        for c in range(4):
            if viol[i, c] > 0:
                r = 4 * i + c
                if c == 0:
                    J[r, 3 * i:3 * i + 3] = rho
                else:
                    J[r, 3 * i + c - 1] = -rho
    return rows, J


def system(basis, X, W, fixed, delta, rho):
    # Residual and Jacobian of moments + penalty; the weight of node `fixed` (or None) is not an unknown.
    N = len(X)
    r = CA.residual(basis, X, W)
    J = CA.jacobian(basis, X, W)
    if rho > 0:
        pr, pJ = penalty(X, delta, rho)
        r = np.r_[r, pr]
        J = np.vstack([J, np.c_[pJ, np.zeros((len(pr), N))]])
    if fixed is not None:
        keep = np.ones(J.shape[1], bool)
        keep[3 * N + fixed] = False
        J = J[:, keep]
    return r, J


def apply(X, W, step, fixed):
    # Add a step to the unknowns (coordinates, then the free weights).
    N = len(X)
    X = X + step[:3 * N].reshape(N, 3)
    W = W.copy()
    free = [i for i in range(N) if i != fixed]
    W[free] = W[free] + step[3 * N:]
    return X, W


def lm(basis, X, W, fixed=None, delta=0.0, rho=0.0, iters=200, tol=1e-28):
    # Levenberg-Marquardt with minimum-norm steps; returns the best point and its squared residual.
    lam = 1e-6
    r, J = system(basis, X, W, fixed, delta, rho)
    f = r @ r
    for _ in range(iters):
        if f < tol:
            break
        G = J.T @ J
        g = J.T @ r
        improved = False
        for _ in range(12):
            try:
                step = -np.linalg.solve(G + lam * np.diag(np.diag(G) + 1e-12), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            Xn, Wn = apply(X, W, step, fixed)
            rn, Jn = system(basis, Xn, Wn, fixed, delta, rho)
            fn = rn @ rn
            if fn < f:
                X, W, r, J, f = Xn, Wn, rn, Jn, fn
                lam = max(lam / 5, 1e-15)
                improved = True
                break
            lam *= 8
        if not improved:
            break
    return X, W, f


def polish(basis, X, W, iters=30):
    # Minimum-norm Gauss-Newton on the pure moment equations.
    for _ in range(iters):
        r = CA.residual(basis, X, W)
        if np.linalg.norm(r) < 1e-15:
            break
        J = CA.jacobian(basis, X, W)
        step = -np.linalg.lstsq(J, r, rcond=None)[0]
        X, W = apply(X, W, step, None)
    return X, W, float(np.linalg.norm(CA.residual(basis, X, W)))


def judge(basis, X, W):
    # Quality of a candidate: residual, smallest weight, smallest barycentric coordinate.
    res = float(np.linalg.norm(CA.residual(basis, X, W)))
    return res, float(W.min()), float(bary(X).min())


def drop_continuation(basis, X0, W0, k, steps, delta, rho):
    # Drive the weight of node k to 0 inside the family, then remove it.
    X = X0.copy()
    W = W0.copy()
    wk = W0[k]
    for s in range(1, steps + 1):
        t = s / steps
        W[k] = wk * (1.0 - t)
        X, W, f = lm(basis, X, W, fixed=k, delta=delta, rho=rho, iters=60)
        mom = np.linalg.norm(CA.residual(basis, X, W))
        if mom > 1e-6 or W.min() < -1e-12:
            return None, s / steps
    keep = np.arange(len(X)) != k
    return (X[keep], W[keep]), 1.0


def drop_noise(basis, X0, W0, k, rng, noise, delta, rho):
    # Remove node k, give its weight to the nearest node, perturb, solve with penalty.
    keep = np.arange(len(X0)) != k
    X = X0[keep].copy()
    W = W0[keep].copy()
    d = np.linalg.norm(X - X0[k], axis=1)
    W[np.argmin(d)] += W0[k]
    X = X + noise * rng.standard_normal(X.shape)
    X, W, f = lm(basis, X, W, delta=delta, rho=rho, iters=400)
    return X, W


def finish(basis, X, W, delta, rho):
    # Pure moment solve after the penalty phase, then a gentle penalty re-solve if nodes went outside.
    X, W, res = polish(basis, X, W)
    if bary(X).min() <= 0 and res < 1e-10:
        Xp, Wp, _ = lm(basis, X, W, delta=delta, rho=rho, iters=300)
        Xp, Wp, resp = polish(basis, Xp, Wp)
        if resp < 1e-12:
            X, W, res = Xp, Wp, resp
    return X, W, res


def maxmin(basis, X0, W0, iters=500):
    # SLSQP: maximise the smallest barycentric coordinate s under all moment equations and w >= 1e-6 (symmetry not kept).
    N = len(X0)
    def unpack(v):
        return v[:3 * N].reshape(N, 3), v[3 * N:4 * N]
    def eq(v):
        X, W = unpack(v)
        return CA.residual(basis, X, W)
    def eq_jac(v):
        X, W = unpack(v)
        return np.c_[CA.jacobian(basis, X, W), np.zeros(len(basis.idx))]
    def ineq(v):
        X, W = unpack(v)
        return np.r_[(bary(X) - v[-1]).ravel(), W - 1e-6]
    J = np.zeros((5 * N, 4 * N + 1))
    for i in range(N):
        J[4 * i, 3 * i:3 * i + 3] = -1
        for c in range(3):
            J[4 * i + c + 1, 3 * i + c] = 1
        J[4 * i:4 * i + 4, -1] = -1
    J[4 * N:, 3 * N:4 * N] = np.eye(N)
    grad = np.r_[np.zeros(4 * N), -1.0]
    v0 = np.r_[X0.ravel(), W0, bary(X0).min()]
    res = minimize(lambda v: -v[-1], v0, jac=lambda v: grad, method="SLSQP",
                   constraints=[{"type": "eq", "fun": eq, "jac": eq_jac}, {"type": "ineq", "fun": ineq, "jac": lambda v: J}],
                   options={"maxiter": iters, "ftol": 1e-15})
    X, W = unpack(res.x)
    X, W, _ = polish(basis, X, W)
    return X, W


def random_start(N, rng):
    # Uniform points in the tetrahedron (Dirichlet(1,1,1,1)), equal weights.
    B = rng.dirichlet(np.ones(4), size=N)
    return B[:, 1:], np.full(N, 1.0 / (6 * N))


def solve_random(basis, N, seed, delta, rho):
    # One random start: uniform nodes, LM with penalty.
    rng = np.random.default_rng(seed)
    X, W = random_start(N, rng)
    X, W, _ = lm(basis, X, W, delta=delta, rho=rho, iters=400)
    return (X, W), seed


def relocate(basis, X0, W0, alpha, delta, rho):
    # Every node outside is mirrored at the faces it violates (negative barycentric coordinates change sign,
    # then normalised), and moved towards the centroid: c + alpha (x - c); the other nodes stay; then LM with penalty.
    B = bary(X0)
    out = B.min(1) < 0
    Bm = np.abs(B[out])
    Bm = Bm / Bm.sum(1)[:, None]
    c = np.full(4, 0.25)
    Bm = c + alpha * (Bm - c)
    X = X0.copy()
    X[out] = Bm[:, 1:]
    X, W, _ = lm(basis, X, W0.copy(), delta=delta, rho=rho, iters=400)
    return (X, W), alpha


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", default="", help="start rule (continuation, noise)")
    ap.add_argument("--degree", type=int, default=0, help="random mode: degree")
    ap.add_argument("--points", type=int, default=0, help="random mode: number of nodes")
    ap.add_argument("--mode", choices=["continuation", "noise", "random", "pull", "relocate"], default="continuation")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--delta", type=float, default=1e-3)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--starts", type=int, default=1, help="noise mode: starts per node")
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--alphas", type=str, default="0,0.25,0.5,0.75", help="relocate mode: scale factors towards the centroid")
    ap.add_argument("--nodes", type=str, default="", help="comma separated node numbers to try (default: all, by weight)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "random":
        rule = {"id": "random", "degree": args.degree}
        X0 = np.zeros((args.points, 3))
        W0 = np.zeros(args.points)
    else:
        rule = json.load(open(args.rule))
        rows = np.array(rule["nodes"], dtype=float)
        X0 = rows[:, :3]
        W0 = rows[:, 3]
    n = int(rule["degree"])
    basis = CA.Basis("tetra", n)
    print(f"start {rule['id']}: N={len(X0)} degree {n}, residual {np.linalg.norm(CA.residual(basis, X0, W0)):.1e}", flush=True)
    order = list(np.argsort(W0))
    if args.mode in ("random", "pull", "relocate"):
        order = [-1]
    if args.nodes:
        order = [int(s) for s in args.nodes.split(",")]
    command = "python " + " ".join(sys.argv)
    best = None
    for k in order:
        t0 = time.time()
        tries = []
        if args.mode == "continuation":
            out, reached = drop_continuation(basis, X0, W0, k, args.steps, args.delta, args.rho)
            if out is not None:
                tries.append((out, None))
            else:
                print(f"node {k} (w={W0[k]:.3e}): continuation stopped at t={reached:.3f}", flush=True)
        elif args.mode == "relocate":
            tries = (relocate(basis, X0, W0, float(a), args.delta, args.rho) for a in args.alphas.split(","))
        elif args.mode == "pull":
            # the start rule itself, only pulled inward by maxmin below
            tries = [((X0.copy(), W0.copy()), None)]
        elif args.mode == "random":
            # a generator: every start is solved and judged before the next one begins
            tries = (solve_random(basis, args.points, args.seed + s, args.delta, args.rho) for s in range(args.starts))
        else:
            tries = ((drop_noise(basis, X0, W0, k, np.random.default_rng(args.seed + 1000 * int(k) + s), args.noise, args.delta, args.rho),
                      args.seed + 1000 * int(k) + s) for s in range(args.starts))
        for (X, W), seed in tries:
            X, W, res = finish(basis, X, W, args.delta, args.rho)
            res, wmin, bmin = judge(basis, X, W)
            if res < 1e-13 and wmin > 0:
                Xm, Wm = maxmin(basis, X, W)
                resm, wminm, bminm = judge(basis, Xm, Wm)
                if resm < 1e-13 and wminm > 0 and bminm > bmin:
                    X, W, res, wmin, bmin = Xm, Wm, resm, wminm, bminm
            pi = res < 1e-13 and wmin > 0 and bmin > 0
            po = res < 1e-13 and wmin > 0 and not pi
            tag = "PI" if pi else ("PO" if po else "--")
            print(f"node {k} seed {seed}: {tag} N={len(X)} res {res:.1e} wmin {wmin:.2e} bmin {bmin:.2e} ({time.time() - t0:.0f} s)", flush=True)
            if pi or po:
                rec = {"degree": n, "points": len(X), "quality": tag, "removed_node": int(k), "seed": seed, "mode": args.mode,
                       "residual": res, "min_weight": wmin, "min_bary": bmin, "start_rule": rule["id"], "command": command,
                       "nodes": [[float(v) for v in x] + [float(w)] for x, w in zip(X, W)]}
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if pi and (best is None or bmin > best):
                    best = bmin
    print("best PI min barycentric coordinate:", best)


if __name__ == "__main__":
    main()
