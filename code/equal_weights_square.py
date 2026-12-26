"""Search square rules on [-1,1]^2 whose nodes all carry the same weight 4/N (family equal_weights).

Nodes come in pairs +-p (central symmetry C2) plus optionally the centre; only the odd-free (even) moments remain.
Start: the lattice of the centres of the m x m cells (deterministic, no seed). It is solved with
Levenberg-Marquardt (bounded to the square) in the node coordinates on the orthonormal Legendre moments; then node
pairs are removed one at a time (the pair with the closest neighbour first) and the system is solved again from the
previous solution, until it no longer converges.

Usage:
    python code/equal_weights_square.py --degree 9 --lattice 6 --out rules/equal_weights/square
"""
import argparse
import os
import sys

import numpy as np
from numpy.polynomial import legendre as leg

TOL = 1e-14
TAG = "EQW"


def basis(degree):
    return [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i) if (i + j) % 2 == 0 and i + j > 0]


def leg_tab(t, degree):
    """Orthonormal Legendre values and derivatives, shape (degree+1, len(t))."""
    v = leg.legvander(t, degree).T
    d = np.zeros_like(v)
    for k in range(1, degree + 1):
        c = np.zeros(k + 1)
        c[k] = 1.0
        d[k] = leg.legval(t, leg.legder(c))
    s = np.sqrt((2 * np.arange(degree + 1) + 1) / 2.0)[:, None]
    return v * s, d * s


def residual_jac(u, degree, centre, idx):
    k = len(u) // 2
    x, y = u[:k], u[k:]
    n_nodes = 2 * k + (1 if centre else 0)
    px, dx = leg_tab(x, degree)
    py, dy = leg_tab(y, degree)
    ii = np.array([i for i, _ in idx])
    jj = np.array([j for _, j in idx])
    # even basis functions: f(-p) = f(p), so a pair contributes twice
    r = 2.0 * (px[ii] * py[jj]).sum(axis=1)
    if centre:
        c0 = leg_tab(np.zeros(1), degree)[0][:, 0]
        r = r + c0[ii] * c0[jj]
    jac = np.hstack([2.0 * dx[ii] * py[jj], 2.0 * px[ii] * dy[jj]]) / n_nodes
    return r / n_nodes, jac


def solve(u, degree, centre, idx):
    from scipy.optimize import least_squares
    res = least_squares(lambda v: residual_jac(v, degree, centre, idx)[0], u,
                        jac=lambda v: residual_jac(v, degree, centre, idx)[1],
                        bounds=(-1, 1), method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=150)
    r = residual_jac(res.x, degree, centre, idx)[0]
    return res.x, float(np.abs(r).max())


def lattice_start(m):
    c = (np.arange(m) + 0.5) / m * 2 - 1
    gx, gy = np.meshgrid(c, c)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    centre = m % 2 == 1
    keep = [p for p in pts if (p[0] > 1e-12) or (abs(p[0]) <= 1e-12 and p[1] > 1e-12)]
    return np.array(keep), centre


def min_gaps(p, centre):
    allp = np.vstack([p, -p] + ([np.zeros((1, 2))] if centre else []))
    k = len(p)
    out = []
    for a in range(k):
        d = np.hypot(*(allp - p[a]).T)
        d[a] = 9
        d[a + k] = 9 if True else d[a + k]
        out.append(d.min())
    return np.array(out)


def search(degree, m, log=print):
    idx = basis(degree)
    p, centre = lattice_start(m)
    k0 = len(p)
    wob = 0.15 / m * np.sin(1.7 * np.arange(2 * k0) ** 1.3 + 0.5)  # deterministic wobble breaks the lattice degeneracy
    u = np.clip(np.concatenate([p[:, 0], p[:, 1]]) + wob, -1, 1)
    u, res = solve(u, degree, centre, idx)
    if res > TOL:
        return None
    best = (u.copy(), centre)
    batch = max(1, len(u) // 2 // 6)
    while True:
        k = len(u) // 2
        pts = np.stack([u[:k], u[k:]], 1)
        order = list(np.argsort(min_gaps(pts, centre)))
        ok = False
        while True:
            b = min(batch, k)
            keep = [i for i in range(k) if i not in set(order[:b])]
            if 2 * len(keep) + (1 if centre else 0) >= len(idx):
                u2 = np.concatenate([u[:k][keep], u[k:][keep]])
                u3, res = solve(u2, degree, centre, idx)
                if res <= TOL:
                    u, ok = u3, True
                    break
            if b == 1:
                break
            batch = max(1, b // 2)
        if not ok:
            for o in order[1:12]:
                keep = [i for i in range(k) if i != o]
                if 2 * len(keep) + (1 if centre else 0) < len(idx):
                    break
                u2 = np.concatenate([u[:k][keep], u[k:][keep]])
                u3, res = solve(u2, degree, centre, idx)
                if res <= TOL:
                    u, ok = u3, True
                    break
        if not ok:
            return best
        best = (u.copy(), centre)
        log("N=%d ok" % (2 * (len(u) // 2) + (1 if centre else 0)))


def to_nodes(u, centre):
    k = len(u) // 2
    pts = [[float(u[i]), float(u[k + i])] for i in range(k)] + [[-float(u[i]), -float(u[k + i])] for i in range(k)]
    if centre:
        pts.append([0.0, 0.0])
    return pts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--lattice", type=int, required=True, help="m of the m x m cell-centre lattice start")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    got = search(a.degree, a.lattice)
    if got is None:
        print("no solution")
        return 1
    u, centre = got
    nodes = to_nodes(u, centre)
    n = len(nodes)
    margin = min(1 - abs(v) for p in nodes for v in p)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    from rule_io import write_rule
    rule = {
        "id": "CA-C2-%02d-%d-%s-%s" % (a.degree, n, "PI" if margin >= 0 else "PO", TAG),
        "family": "equal_weights", "domain": "square", "dimension": 2, "degree": a.degree, "points": n,
        "quality": "PI" if margin >= 0 else "PO", "symmetry": "none", "origin": "found",
        "author": "Claude (AI-assisted)", "status": "numerical",
        "method": "Equal weights 4/N. Central symmetry; start: cell-centre lattice m x m, Levenberg-Marquardt on the even Legendre moments, then node pairs are removed while the system stays solvable",
        "reproduce": {"script": "code/equal_weights_square.py", "seed": None, "command": "python " + " ".join(sys.argv)},
        "nodes": nodes, "weights": [4.0 / n] * n,
    }
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, rule["id"] + ".json")
    write_rule(path, rule)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
