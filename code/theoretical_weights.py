#!/usr/bin/env python3
"""Rules whose weights are the theoretical weights of their nodes (family theoretical_weights, tag TW).

The weights are not unknowns: for nodes x_1..x_N they are w_i = W rho(x_i) / sum_j rho(x_j), with W the
volume and rho the density of nodes spread evenly in angle coordinates (the same as theoWeight on the page):
    interval, square, cube: rho = prod sqrt(1 - x_k^2)        (x = cos(theta))
    triangle, tetrahedron:  rho = sqrt(prod lambda_i)          (lambda_i = u_i^2, u on the unit sphere)
Only the nodes are unknown; the moment equations are solved with Levenberg-Marquardt in angle coordinates.

Interval: symmetric nodes +-cos(theta_j); N = degree (even degree) or degree - 1 (odd degree) nodes are
enough and, in the tests, the least possible number; one deterministic start (equal angles).
Triangle: C3 symmetric orbits, start = nested rings of code/triangle_ring_start.py scaled to N nodes.

Usage:
    python code/theoretical_weights.py --domain interval --degrees 1-31 --out rules/theoretical_weights/interval
    python code/theoretical_weights.py --domain triangle --degrees 2-14 --out rules/theoretical_weights/triangle
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from numpy.polynomial import legendre as L
from numpy.polynomial.legendre import leggauss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
TOL = 1e-13


def theo_weights(rho, volume):
    return volume * rho / rho.sum()


# ---- interval -----------------------------------------------------------------------------------
def interval_nodes(theta_half, n):
    t = np.asarray(theta_half, float)
    ang = np.concatenate([t, np.pi - t, [np.pi / 2] if n % 2 else []])
    return np.sort(ang)


def interval_resid(th, n, degree):
    ang = interval_nodes(th, n)
    x = np.cos(ang)
    w = theo_weights(np.sin(ang), 2.0)
    out = []
    for k in range(2, degree + 1, 2):
        c = np.zeros(k + 1)
        c[k] = 1.0
        out.append(w @ L.legval(x, c))
    return np.array(out)


def lm(fun, p, it=200, tol=1e-15):
    f = fun(p)
    lam = 1e-3
    for _ in range(it):
        if len(f) == 0 or np.abs(f).max() < tol:
            break
        J = np.empty((len(f), len(p)))
        for j in range(len(p)):
            e = np.zeros(len(p))
            e[j] = 1e-7
            J[:, j] = (fun(p + e) - fun(p - e)) / 2e-7
        A = J.T @ J
        g = J.T @ f
        ok = False
        for _ in range(40):
            s = np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-14 * np.eye(len(p))), -g)
            fn = fun(p + s)
            if fn @ fn < f @ f:
                p, f, lam, ok = p + s, fn, max(lam / 4, 1e-14), True
                break
            lam *= 4
        if not ok:
            break
    return p, f


def interval_rule(degree):
    """(n, nodes, weights) with the fewest nodes for the degree (symmetric, theoretical weights) or None."""
    for n in range(1, 3 * degree + 3):
        m = n // 2
        if m == 0 and degree > 1:
            continue
        for start in ((np.arange(n) + 0.5) * np.pi / n, np.arange(1, n + 1) * np.pi / (n + 1)):
            th0 = np.sort(start)[:m]
            th, f = lm(lambda p: interval_resid(p, n, degree), th0)
            ang = interval_nodes(th, n)
            if (len(f) == 0 or np.abs(f).max() < TOL) and np.all(np.diff(ang) > 1e-6) and ang[0] > 0:
                return n, np.cos(ang), theo_weights(np.sin(ang), 2.0)
    return None


# ---- triangle -----------------------------------------------------------------------------------
_cache = {}


def _basis(degree):
    """Orthonormal C3-invariant polynomial basis (columns of T) with the integrals of its members."""
    if degree in _cache:
        return _cache[degree]
    x, wq = leggauss(degree + 3)
    x, wq = (x + 1) / 2, wq / 2
    U, V = np.meshgrid(x, x, indexing="ij")
    WU, WV = np.meshgrid(wq, wq, indexing="ij")
    l1, l2 = U.ravel(), ((1 - U) * V).ravel()
    W = (WU * WV * (1 - U)).ravel()
    W = W / W.sum()
    P = np.stack([l1, l2, 1 - l1 - l2], 1)

    def cols(P):
        T1 = np.cos(np.outer(np.arccos(np.clip(2 * P[:, 0] - 1, -1, 1)), np.arange(degree + 1)))
        T2 = np.cos(np.outer(np.arccos(np.clip(2 * P[:, 1] - 1, -1, 1)), np.arange(degree + 1)))
        return np.stack([T1[:, i] * T2[:, j] for i in range(degree + 1) for j in range(degree + 1 - i)], 1)

    def symcols(P):
        return sum(cols(np.roll(P, s, axis=1)) for s in range(3)) / 3

    A = np.sqrt(W)[:, None] * symcols(P)
    Uu, S, Vt = np.linalg.svd(A, full_matrices=False)
    k = int((S > 1e-11 * S[0]).sum())
    out = (symcols, Vt[:k].T / S[:k], np.sqrt(W) @ Uu[:, :k], k)
    _cache[degree] = out
    return out


def triangle_points(par, centroid):
    a, b = par[:, 0], par[:, 1]
    u = np.stack([np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)], 1)
    lam = u * u
    pts = np.concatenate([np.roll(lam, s, axis=1) for s in range(3)], 0)
    return np.vstack([pts, [1 / 3] * 3]) if centroid else pts


def triangle_resid(p, degree, centroid):
    symcols, T, tgt, _ = _basis(degree)
    pts = triangle_points(p.reshape(-1, 2), centroid)
    w = theo_weights(np.sqrt(pts.prod(1)), 1.0)
    return w @ (symcols(pts) @ T) - tgt


def triangle_start(n_target):
    import cubature_generic as cg
    import triangle_ring_start as trs
    de = 1
    while cg.counting_value("simplex", 2, de) < n_target:
        de += 1
    z = cg.counting_value("simplex", 2, de)
    _, n, centroid, _, _, reps = trs.build_start(de, extra=n_target - z)
    a = np.arccos(np.clip(reps[:, 0], -1, 1))
    b = np.arctan2(reps[:, 2], reps[:, 1])
    return n, centroid, np.stack([a, b], 1).ravel()


def triangle_rule(degree, n_from, n_to):
    for nt in range(n_from, n_to + 1):
        n, centroid, p0 = triangle_start(nt)
        p, f = lm(lambda p: triangle_resid(p, degree, centroid), p0, it=120, tol=1e-13)
        if np.abs(f).max() < TOL:
            pts = triangle_points(p.reshape(-1, 2), centroid)
            D = np.linalg.norm(pts[:, None] - pts[None], axis=2) + np.eye(len(pts))
            if D.min() > 1e-4:
                return len(pts), pts[:, 1:], theo_weights(np.sqrt(pts.prod(1)), 0.5)
    return None


# ---- files --------------------------------------------------------------------------------------
def write_rule(out, domain, degree, X, w, method, command):
    from rule_io import dumps_rule
    code = {"interval": "C1", "triangle": "T2"}[domain]
    rid = "CA-%s-%02d-%d-PI-TW" % (code, degree, len(w))
    rule = {"id": rid, "family": "theoretical_weights", "domain": domain, "dimension": X.shape[1], "degree": degree,
            "points": len(w), "quality": "PI", "origin": "found", "method": method,
            "reproduce": {"script": "code/theoretical_weights.py", "seed": None, "command": command},
            "status": "unproven", "nodes": [list(map(float, r)) for r in X], "weights": [float(v) for v in w]}
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, rid + ".json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps_rule(rule))
    return path


def parse_range(s):
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["interval", "triangle"], required=True)
    ap.add_argument("--degrees", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-from", type=int, default=0, help="triangle: first node count to try")
    a = ap.parse_args()
    for d in parse_range(a.degrees):
        cmd = "python code/theoretical_weights.py --domain %s --degrees %d --out %s" % (a.domain, d, a.out)
        if a.domain == "interval":
            r = interval_rule(d)
            if r is None:
                print(d, "no rule", flush=True)
                continue
            n, x, w = r
            method = ("Symmetric nodes, weights w_i = 2 sqrt(1-x_i^2) / sum_j sqrt(1-x_j^2) (not unknowns), only the nodes solved "
                      "with Levenberg-Marquardt in the angle theta = arccos x from equal-angle starts")
            print(write_rule(a.out, "interval", d, x[:, None], w, method, cmd), flush=True)
        else:
            import cubature_generic as cg
            z = cg.counting_value("simplex", 2, d)
            r = triangle_rule(d, max(a.n_from, z), 4 * z)
            if r is None:
                print(d, "no rule", flush=True)
                continue
            n, X, w = r
            method = ("C3 symmetric, weights w_i = (1/2) sqrt(l1 l2 l3)_i / sum_j sqrt(l1 l2 l3)_j (not unknowns), only the nodes solved with "
                      "Levenberg-Marquardt in the sphere angles (lambda = u^2) from the ring start of code/triangle_ring_start.py")
            print(write_rule(a.out, "triangle", d, X, w, method, cmd), flush=True)


if __name__ == "__main__":
    main()
