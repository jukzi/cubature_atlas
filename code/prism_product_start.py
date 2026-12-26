"""Prism rule from a product start: an atlas triangle rule times Gauss-Legendre points in z, then node reduction.

The product rule is exact to the degree from the start; the mirror symmetry z -> -z is kept (pairs +-t and, for an odd
number of Gauss points, nodes on z = 0).  Orbits (pairs / singles) with the smallest weights are removed in batches and
the moment equations are solved again from the remaining nodes; a batch is halved when the solve fails.
Deterministic.  Usage: python code/prism_product_start.py DEGREE TRIANGLE_RULE.json [--out DIR]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import cubature_atlas as C
import prism_search as PS


def product_start(n, tri):
    m = n // 2 + 1
    g, gw = np.polynomial.legendre.leggauss(m)
    T = np.array(tri["nodes"], float)
    X2, W2 = T[:, :2], T[:, 2] if T.shape[1] > 2 else np.array(tri["weights"], float)
    if "weights" in tri:
        X2, W2 = T[:, :2], np.array(tri["weights"], float)
    # collapsed coordinates of the triangle nodes: u = x / (1 - y), v = y
    uv = np.c_[np.clip(X2[:, 0] / np.maximum(1 - X2[:, 1], 1e-300), 0, 1), X2[:, 1]]
    pairs, wp, singles = [], [], []
    for z, w in zip(g, gw):
        if z > 1e-12:
            for (u, v), wt in zip(uv, W2):
                pairs.append([u, v, z]); wp.append(wt * w / 2.0 * 1.0)
        elif abs(z) <= 1e-12:
            for (u, v), wt in zip(uv, W2):
                singles.append([u, v, wt * w / 2.0])
    # the atlas triangle weights sum to 1/2; the prism has volume 1 with z in [-1,1] (weight w / 2 * 2 for the volume
    # element dz = 2 dt): scale to the total volume 1
    pr, wp, sg = np.array(pairs), np.array(wp), np.array(singles).reshape(-1, 3)
    tot = 2 * wp.sum() + sg[:, 2].sum()
    return pr, wp / tot, np.c_[sg[:, :2], sg[:, 2] / tot]


def reduce_z2(n, par, log):
    pr, wp, sg = par
    k = 8
    while True:
        P, S = len(wp), len(sg)
        orb = [(2 * wp[i], "p", i) for i in range(P)] + [(sg[j, 2], "s", j) for j in range(S)]
        orb.sort(key=lambda t: t[0])
        ok = False
        while k >= 1 and not ok:
            drop = orb[:k]
            dp = {i for _, t, i in drop if t == "p"}
            ds = {i for _, t, i in drop if t == "s"}
            pr2 = np.array([pr[i] for i in range(P) if i not in dp]); wp2 = np.array([wp[i] for i in range(P) if i not in dp])
            sg2 = np.array([sg[i] for i in range(S) if i not in ds]).reshape(-1, 3)
            t0 = time.time()
            try:
                X, W, err = PS.solve_z2(n, 2 * len(wp2) + len(sg2), 0, max_nfev=60, init=(pr2, wp2, sg2))
                good = err < 1e-13 and W.min() > 0 and C.margin("prism", X) >= -1e-12
            except Exception as e:
                good = False
            log("  drop %d orbits -> %d nodes: %s (%.0f s)" % (k, 2 * len(wp2) + len(sg2), "ok" if good else "fail", time.time() - t0))
            if good:
                pr, wp, sg = PS.solve_z2.last
                ok = True
            else:
                k //= 2
        if not ok:
            return X if False else None, (pr, wp, sg)
        k = max(k, 1) * 2 if k < 16 else k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("degree", type=int)
    ap.add_argument("triangle")
    ap.add_argument("--out")
    a = ap.parse_args()
    tri = json.load(open(a.triangle))
    par = product_start(a.degree, tri)
    log = lambda s: print(s, flush=True)
    log("start: %d nodes" % (2 * len(par[1]) + len(par[2])))
    _, par = reduce_z2(a.degree, par, log)
    pr, wp, sg = par
    N = 2 * len(wp) + len(sg)
    X, W, err = PS.solve_z2(a.degree, N, 0, init=par)
    log("final: %d nodes, residual %.2e, min w %.2e" % (N, err, W.min()))
    if a.out and err < 1e-13:
        os.makedirs(a.out, exist_ok=True)
        rid = "CA-W3-%02d-%d-PI-MPC" % (a.degree, N)
        rule = {"id": rid, "family": PS.FAMILY, "domain": "prism", "dimension": 3, "degree": a.degree, "points": N,
                "quality": "PI", "origin": "found",
                "method": "Product of an atlas triangle rule and Gauss-Legendre points in z with mirror symmetry z -> -z, then node reduction.",
                "author": "Claude (AI-assisted)",
                "reproduce": {"script": "code/prism_product_start.py", "seed": None,
                              "command": "python code/prism_product_start.py %d %s --out results" % (a.degree, a.triangle)},
                "nodes": [[float(v) for v in p] for p in X], "weights": [float(w) for w in W]}
        from rule_io import write_rule
        write_rule(os.path.join(a.out, rid + ".json"), rule)


if __name__ == "__main__":
    main()
