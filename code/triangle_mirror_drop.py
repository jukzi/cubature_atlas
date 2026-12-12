"""triangle_mirror_drop: a mirror symmetric (D1) triangle rule with one node less, started from a stored mirror symmetric rule.
A D1 rule (mirror y <-> 1 - x - y, axis y = (1 - x) / 2) with a pairs and b nodes on the axis has N = 2a + b nodes and U = 3a + 2b unknowns; the D1 invariant moments of degree n are M_G = (M + floor(n / 2) + 1) / 2
(M = (n + 1)(n + 2) / 2).  An unsymmetric rule with N - 1 nodes has 3 (N - 1) unknowns, fewer than M when N = M / 3, but a D1 rule with N - 1 nodes can still have U >= M_G when it has more nodes on the axis.
From the rule (a, b): one pair is merged into one axis node (a - 1, b + 1: one node less) and k further pairs are split into two axis nodes each (a - 1, b + 2 per pair: node count unchanged, one unknown more),
so the start has a - 1 - k pairs, b + 1 + 2k axis nodes and N - 1 nodes.  The merged node sits at the mirror image mean of the pair with the sum of its weights; a split pair gives two axis nodes at x -+ |y - y'| / 2 with the weight of one pair node each.
Every choice of the merged pair and of the k split pairs (all combinations, in a fixed order) is solved once with Levenberg-Marquardt (scipy least_squares, method lm) on the D1 parameters,\nor with --bounded by the trust region method with box bounds; no random numbers.
A solution (residual below --tol) with all weights positive and all nodes inside is a PI rule; every result is appended to <out>/summary.txt, every solution written to <out>/solution_<deg>_<N>_<i>.json with the command.
Usage: python code/triangle_mirror_drop.py --rule rules/minimal_pointcount_for_degree_n_PI/triangle/CA-T2-13-35-PI-MPC.json --split 1 --out mirror_drop_out
Needs numpy and scipy (code/cubature_atlas.py)."""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubature_atlas as C
from rule_io import unpack_rule


def mirror(X):
    """mirror image (x, y) -> (x, 1 - x - y)"""
    return np.c_[X[:, 0], 1 - X[:, 0] - X[:, 1]]


def split_rule(X, W, tol=1e-9):
    """axis nodes (x, w) and pairs (x, y, w) of a D1 rule; each pair once"""
    Y = mirror(X)
    axis = []
    pairs = []
    used = np.zeros(len(X), bool)
    for i in range(len(X)):
        if used[i]:
            continue
        if abs(X[i, 1] - Y[i, 1]) < tol:
            axis.append((X[i, 0], W[i]))
            used[i] = True
            continue
        d = np.abs(X - Y[i]).sum(1)
        d[i] = np.inf
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] > 1e-7:
            raise SystemExit("rule is not mirror symmetric at node %d" % i)
        pairs.append((X[i, 0], X[i, 1], W[i]))
        used[i] = True
        used[j] = True
    return axis, pairs


def unpack(p, na, npair):
    """parameter vector -> nodes, weights"""
    ta = p[0:na]
    wa = p[na:2 * na]
    q = p[2 * na:].reshape(npair, 3)
    Xa = np.c_[ta, (1 - ta) / 2]
    Xp = q[:, 0:2]
    X = np.r_[Xa, Xp, mirror(Xp)]
    W = np.r_[wa, q[:, 2], q[:, 2]]
    return X, W


def jac_d1(B, p, na, npair):
    """Jacobian of the moment residual with respect to the D1 parameters (chain rule on C.jacobian)"""
    X, W = unpack(p, na, npair)
    N = len(X)
    J = C.jacobian(B, X, W)
    Jx = J[:, 0:2 * N:2]
    Jy = J[:, 1:2 * N:2]
    Jw = J[:, 2 * N:]
    cols = []
    for i in range(na):
        cols.append(Jx[:, i] - 0.5 * Jy[:, i])
    for i in range(na):
        cols.append(Jw[:, i])
    for k in range(npair):
        a = na + k
        b = na + npair + k
        cols.append(Jx[:, a] + Jx[:, b] - Jy[:, b])
        cols.append(Jy[:, a] - Jy[:, b])
        cols.append(Jw[:, a] + Jw[:, b])
    return np.array(cols).T


def solve(B, axis, pairs, steps, bounded=False):
    na = len(axis)
    npair = len(pairs)
    p0 = np.r_[[a[0] for a in axis], [a[1] for a in axis], np.array(pairs, float).reshape(-1)]

    def f(p):
        X, W = unpack(p, na, npair)
        return C.residual(B, X, W)

    def jf(p):
        return jac_d1(B, p, na, npair)
    if bounded:
        # box bounds: axis position in [0, 1], weights >= 0, pair coordinates in [0, 1] (the triangle side x + y <= 1 is not a box bound; checked afterwards)
        lo = np.r_[np.zeros(na), np.zeros(na), np.zeros(3 * npair)]
        hi = np.r_[np.ones(na), np.full(na, np.inf), np.tile([1.0, 1.0, np.inf], npair)]
        p0 = np.clip(p0, lo + 1e-9, np.minimum(hi - 1e-9, 1e300))
        sol = least_squares(f, p0, jac=jf, method="trf", bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=steps)
    else:
        sol = least_squares(f, p0, jac=jf, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=steps)
    X, W = unpack(sol.x, na, npair)
    return X, W, float(np.abs(f(sol.x)).max())


def bary_min(X):
    return float(np.c_[X, 1 - X.sum(1)].min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", required=True)
    ap.add_argument("--split", type=int, default=1, help="number k of pairs split into two axis nodes")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--tol", type=float, default=1e-13)
    ap.add_argument("--bounded", action="store_true", help="trust region with box bounds (weights >= 0, coordinates in [0, 1]) instead of unbounded LM")
    ap.add_argument("--out", default="mirror_drop_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cmd = "python " + " ".join(sys.argv)
    r = unpack_rule(json.load(open(a.rule)))
    n = r["degree"]
    X = np.array(r["nodes"], float)[:, 0:2]
    W = np.array(r["weights"], float)
    axis, pairs = split_rule(X, W)
    B = C.Basis("triangle", n)
    M = len(B.T)
    MG = (M + n // 2 + 1) // 2
    na = len(axis) + 1 + 2 * a.split
    npair = len(pairs) - 1 - a.split
    N = na + 2 * npair
    print("degree %d, rule: %d pairs, %d axis nodes; start: %d pairs, %d axis nodes, N %d, unknowns %d, D1 moments %d" % (n, len(pairs), len(axis), npair, na, N, 3 * npair + 2 * na, MG), flush=True)
    summary = open(os.path.join(a.out, "summary.txt"), "a")
    found = 0
    run = 0
    for i in range(len(pairs)):
        rest = [j for j in range(len(pairs)) if j != i]
        for S in itertools.combinations(rest, a.split):
            t0 = time.time()
            x, y, w = pairs[i]
            ym = 1 - x - y
            ax = list(axis)
            ax.append((x, 2 * w))
            for j in S:
                xj, yj, wj = pairs[j]
                s = abs(yj - (1 - xj - yj)) / 2
                ax.append((xj - s, wj))
                ax.append((xj + s, wj))
            pr = [pairs[j] for j in rest if j not in S]
            Xs, Ws, res = solve(B, ax, pr, a.steps, a.bounded)
            dist = bary_min(Xs)
            wmin = float(Ws.min())
            pi = res < a.tol and dist > 0 and wmin > 0
            line = "run %d merge %d split %s: residual %.2e, min bary %.3e, min weight %.3e%s, %.1fs" % (run, i, list(S), res, dist, wmin, " PI" if pi else "", time.time() - t0)
            print(line, flush=True)
            summary.write(line + " | " + cmd + "\n")
            summary.flush()
            if res < a.tol:
                out = {"degree": n, "points": N, "quality": "PI" if pi else "PO", "residual": res, "min_bary": dist, "min_weight": wmin, "merge": i, "split": list(S), "command": cmd,
                       "nodes": [[float(Xs[k, 0]), float(Xs[k, 1]), float(Ws[k])] for k in range(N)]}
                json.dump(out, open(os.path.join(a.out, "solution_%d_%d_%d.json" % (n, N, run)), "w"), indent=1)
                found += 1
            run += 1
    print("%d runs, %d solutions" % (run, found))


if __name__ == "__main__":
    main()
