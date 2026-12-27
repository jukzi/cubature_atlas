"""Prism rules with the rotation symmetry C3 (cyclic permutation of the triangle vertices), node reduction from a start rule.

Orbits: general orbits of three nodes ((x, y, z) and its two cyclic images; parameters u, v, t with x = u (1 - v), y = v,
z = 2 t - 1, weight w) and single nodes on the axis ((1/3, 1/3, z), parameters t, w).  Start from a rule file (all nodes
are grouped into C3 orbits) and remove the orbit of smallest weight while the moment equations stay solvable.
Usage: python code/prism_c3_search.py START_RULE.json [--out DIR]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import cubature_atlas as C
from prism_search import FAMILY, to_collapsed

IMG = [np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[0.0, 1.0], [-1.0, -1.0]]), np.array([[-1.0, -1.0], [1.0, 0.0]])]
OFF = [np.zeros(2), np.array([0.0, 1.0]), np.array([1.0, 0.0])]


def orbits_of(X, W, tol=1e-9):
    """Group the nodes into C3 orbits; returns general (u, v, t, w) and axis (t, w) parameter lists."""
    keyd, reps = {}, []
    for p, w in zip(X, W):
        xy = p[:2]
        imgs = [IMG[k] @ xy + OFF[k] for k in range(3)]
        key = min(tuple(np.round([q[0], q[1], p[2]], 7)) for q in imgs)
        if key in keyd:
            continue
        keyd[key] = 1
        if np.allclose(imgs[0], imgs[1], atol=tol):
            reps.append(("a", (p[2] + 1) / 2, w))
        else:
            reps.append(("g", p, w))
    gen = [(to_collapsed(np.array([p]))[0], w) for t, p, w in reps if t == "g"]
    axis = [(t, w) for t, t_, w in [(r[0], r[1], r[2]) for r in reps] if t == "a" for t in [t_]] if False else [(r[1], r[2]) for r in reps if r[0] == "a"]
    g = np.array([q for q, _ in gen]); wg = np.array([w for _, w in gen])
    return g, wg, np.array([a for a, _ in axis]), np.array([w for _, w in axis])


def pack(g, wg, ta, wa):
    return np.r_[g.ravel(), wg, ta, wa]


def unpack(x, G, A):
    return x[:3 * G].reshape(G, 3), x[3 * G:4 * G], x[4 * G:4 * G + A], x[4 * G + A:]


def solve(n, x0, G, A, max_nfev=80):
    B = C.Basis("prism", n, check_ortho=n <= 30)

    def expand(x):
        g, wg, ta, wa = unpack(x, G, A)
        P = []
        for u, v, t in g:
            xy = np.array([u * (1 - v), v])
            for k in range(3):
                q = IMG[k] @ xy + OFF[k]
                P.append([q[0], q[1], 2 * t - 1])
        for t in ta:
            P.append([1 / 3, 1 / 3, 2 * t - 1])
        return np.array(P), np.r_[np.repeat(wg, 3), wa]

    def res(x):
        X, W = expand(x)
        return C.residual(B, X, W)

    def jac(x):
        X, W = expand(x)
        g, _, _, _ = unpack(x, G, A)
        J = C.jacobian(B, X, W)
        N2 = len(W)
        out = np.zeros((J.shape[0], len(x)))
        for i in range(G):
            u, v = g[i, 0], g[i, 1]
            D0 = np.array([[1 - v, -u], [0.0, 1.0]])
            for k in range(3):
                r = 3 * i + k
                D = np.zeros((3, 3)); D[:2, :2] = IMG[k] @ D0; D[2, 2] = 2.0
                out[:, 3 * i:3 * i + 3] += J[:, 3 * r:3 * r + 3] @ D
                out[:, 3 * G + i] += J[:, 3 * N2 + r]
        for j in range(A):
            r = 3 * G + j
            out[:, 4 * G + j] = 2.0 * J[:, 3 * r + 2]
            out[:, 4 * G + A + j] = J[:, 3 * N2 + r]
        return out

    lo = np.zeros(len(x0))
    hi = np.r_[np.ones(3 * G), np.full(G, np.inf), np.ones(A), np.full(A, np.inf)]
    x0 = np.clip(x0, lo, np.where(np.isinf(hi), x0 + 1, hi))
    r = least_squares(res, x0, jac=jac, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev)
    X, W = expand(r.x)
    solve.last = r.x
    return X, W, float(np.abs(C.residual(B, X, W)).max())


def reduce_orbits(n, g, wg, ta, wa, log=print):
    k = 4
    while True:
        G, A = len(wg), len(wa)
        ow = np.r_[3 * wg, wa]  # total weight of the orbits
        ok = False
        while k >= 1 and not ok and len(ow) - k >= 1:
            drop = set(np.argsort(ow)[:k].tolist())
            kg = [i for i in range(G) if i not in drop]
            ka = [j for j in range(A) if G + j not in drop]
            x0 = pack(g[kg], wg[kg], ta[ka], wa[ka])
            t0 = time.time()
            try:
                X, W, err = solve(n, x0, len(kg), len(ka))
                ok = err < 1e-13 and W.min() > 0 and C.margin("prism", X) >= -1e-12
            except Exception:
                ok = False
            log("  drop %d orbits -> %d nodes: %s (%.0f s)" % (k, 3 * len(kg) + len(ka), "ok" if ok else "fail", time.time() - t0))
            if ok:
                g, wg, ta, wa = unpack(solve.last, len(kg), len(ka))
            else:
                k //= 2
        if not ok:
            return g, wg, ta, wa
        k = min(k * 2, 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start")
    ap.add_argument("--out")
    a = ap.parse_args()
    r = json.load(open(a.start)); n = r["degree"]
    A_ = np.array(r["nodes"]); X0 = A_[:, :3]; W0 = A_[:, 3] if A_.shape[1] > 3 else np.array(r["weights"])
    g, wg, ta, wa = orbits_of(X0, W0)
    print("start: %d general orbits, %d axis nodes = %d nodes (rule has %d)" % (len(wg), len(wa), 3 * len(wg) + len(wa), len(W0)), flush=True)
    g, wg, ta, wa = reduce_orbits(n, g, wg, ta, wa)
    G, A = len(wg), len(wa)
    X, W, err = solve(n, pack(g, wg, ta, wa), G, A)
    N = len(W)
    print("final: %d nodes residual %.2e min w %.2e" % (N, err, W.min()), flush=True)
    if a.out and err < 1e-13 and N < len(W0):
        os.makedirs(a.out, exist_ok=True)
        rid = "CA-W3-%02d-%d-PI-MPC" % (n, N)
        rule = {"id": rid, "family": FAMILY, "domain": "prism", "dimension": 3, "degree": n, "points": N, "quality": "PI",
                "origin": "found", "symmetry": "c3",
                "method": "Start: rule %s; node reduction with the rotation symmetry C3 (remove the orbit of smallest weight, solve again)." % r["id"],
                "author": "Claude (AI-assisted)",
                "reproduce": {"script": "code/prism_c3_search.py", "seed": None, "command": "python code/prism_c3_search.py START.json --out results"},
                "nodes": [[float(v) for v in p] for p in X], "weights": [float(w) for w in W]}
        from rule_io import write_rule
        write_rule(os.path.join(a.out, rid + ".json"), rule)


if __name__ == "__main__":
    main()
