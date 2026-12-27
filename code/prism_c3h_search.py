"""Search for prism rules with the symmetry C3h = Z2 (z -> -z) x C3 (cyclic permutation of the triangle vertices).

Orbits: G general orbits of six nodes ((x, y, +-t) and its two cyclic images), one pair on the axis through the centroid
((1/3, 1/3, +-t)) and one node in the centre (1/3, 1/3, 0).  Unknowns per general orbit: (u, v, t, w) with x = u (1 - v),
y = v; only the moments even in z are used (the others vanish by symmetry).  Bounded least squares with a complex-step
Jacobian.  Start: Halton points in the fundamental domain.  Usage: python code/prism_c3h_search.py DEGREE N [--attempts K] [--out DIR]
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import cubature_atlas as C
from prism_search import halton, FAMILY

# cyclic images of (x, y) with barycentric (1 - x - y, x, y): (x, y) -> (y, 1 - x - y) -> (1 - x - y, x)
IMG = [np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[0.0, 1.0], [-1.0, -1.0]]), np.array([[-1.0, -1.0], [1.0, 0.0]])]
OFF = [np.zeros(2), np.array([0.0, 1.0]), np.array([1.0, 0.0])]


def solve(n, N, offset, max_nfev=300):
    B = C.Basis("prism", n)
    G = max(1, (N - 3) // 6)
    npar = 4 * G + 2  # + (t_axis, w_axis) + w_centre... centre weight and axis pair (t, w)
    npar = 4 * G + 3
    even = np.array([t[-1] % 2 == 0 for t in B.idx])
    H = 0.05 + 0.9 * halton(G + 1, 3, offset)

    def expand(x):
        g = x[:3 * G].reshape(G, 3)
        wg = x[3 * G:4 * G]
        ta, wa, wc = x[4 * G:4 * G + 3]
        P, WW = [], []
        for u, v, t in g:
            xy = np.array([u * (1 - v), v])
            for k in range(3):
                q = IMG[k] @ xy + OFF[k]
                P += [[q[0], q[1], t], [q[0], q[1], -t]]
        P += [[1 / 3, 1 / 3, ta], [1 / 3, 1 / 3, -ta], [1 / 3, 1 / 3, 0.0]]
        W = np.r_[np.repeat(wg, 6), wa, wa, wc]
        return np.array(P), W

    def res(x):
        X, W = expand(x)
        return C.residual(B, X, W)[even]

    def jac(x):
        X, W = expand(x)
        g = x[:3 * G].reshape(G, 3)
        J = C.jacobian(B, X, W)[even]
        N2 = len(W)
        out = np.zeros((J.shape[0], npar))
        for i in range(G):
            u, v = g[i, 0], g[i, 1]
            D0 = np.array([[1 - v, -u], [0.0, 1.0]])
            for k in range(3):
                for s, sg in ((0, 1.0), (1, -1.0)):
                    r = 6 * i + 2 * k + s
                    Dxy = IMG[k] @ D0
                    D = np.zeros((3, 3)); D[:2, :2] = Dxy; D[2, 2] = sg
                    out[:, 3 * i:3 * i + 3] += J[:, 3 * r:3 * r + 3] @ D
                    out[:, 3 * G + i] += J[:, 3 * N2 + r]
        r0 = 6 * G
        out[:, 4 * G] = J[:, 3 * r0 + 2] - J[:, 3 * (r0 + 1) + 2]
        out[:, 4 * G + 1] = J[:, 3 * N2 + r0] + J[:, 3 * N2 + r0 + 1]
        out[:, 4 * G + 2] = J[:, 3 * N2 + r0 + 2]
        return out

    wv = C.VOL["prism"] / (6 * G + 3)
    x0 = np.r_[H[:G].ravel(), np.full(G, wv), H[G, 2], 2 * wv, wv]
    lo = np.zeros(npar)
    hi = np.r_[np.ones(3 * G), np.full(G, np.inf), 1.0, np.inf, np.inf]
    r = least_squares(res, x0, jac=jac, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev)
    X, W = expand(r.x)
    return X, W, float(np.abs(C.residual(B, X, W)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("degree", type=int)
    ap.add_argument("points", type=int)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    for k in range(a.attempts):
        t = time.time()
        X, W, err = solve(a.degree, a.points, k * a.points)
        N = len(W)
        print("degree %d N %d attempt %d residual %.2e min w %.3e margin %.2e (%.0f s)" % (
            a.degree, N, k, err, W.min(), C.margin("prism", X), time.time() - t), flush=True)
        if err < 1e-13 and W.min() > 0 and C.margin("prism", X) >= -1e-12:
            if a.out:
                os.makedirs(a.out, exist_ok=True)
                rid = "CA-W3-%02d-%d-PI-MPC" % (a.degree, N)
                rule = {"id": rid, "family": FAMILY, "domain": "prism", "dimension": 3, "degree": a.degree, "points": N,
                        "quality": "PI", "origin": "found", "symmetry": "c3h",
                        "method": "Bounded least squares from a Halton start in the fundamental domain with the symmetry C3h (mirror in z and cyclic permutation of the triangle).",
                        "author": "Claude (AI-assisted)",
                        "reproduce": {"script": "code/prism_c3h_search.py", "seed": None,
                                      "command": "python code/prism_c3h_search.py %d %d --attempts %d --out results" % (a.degree, a.points, a.attempts)},
                        "nodes": [[float(v) for v in p] for p in X], "weights": [float(w) for w in W]}
                from rule_io import write_rule
                write_rule(os.path.join(a.out, rid + ".json"), rule)
            return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
