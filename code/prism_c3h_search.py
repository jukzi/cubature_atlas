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


def lattice_start(G):
    """Ordered start in the fundamental domain (z > 0, third of the triangle where lambda_2 = y is largest): z planes
    equally spaced in the angle (z = cos theta, distance of the outer planes to the faces half a plane distance),
    in each plane a grid in angle coordinates of the collapsed triangle (y = sin^2(pi s / 2), x = (1 - y) sin^2(pi r / 2)),
    shifted from plane to plane by half a step into the gaps (close packing).  The grid sizes are chosen so that the
    number of points is G (the points farthest from the planes' centre are dropped if there are up to 4 % too many)."""
    best = None
    for mu in range(3, 400):
        r = (np.arange(mu) + 0.5) / mu
        pts = {}
        for off in (0.0, 0.5):
            rr = (np.arange(mu) + 0.5 + off * (np.arange(mu) >= 0)) / (mu + 1 if off else mu)
            u = np.sin(np.pi * rr / 2) ** 2
            v = np.sin(np.pi * rr / 2) ** 2
            U, V = np.meshgrid(u, v, indexing="ij")
            x, y = U * (1 - V), V
            ok = (y >= x) & (y >= 1 - x - y)
            pts[off] = np.c_[U[ok], V[ok]]
        n2 = (len(pts[0.0]) + len(pts[0.5])) / 2
        if n2 == 0:
            continue
        for mz in range(2, 400):
            cnt = int(np.ceil(mz / 2) * len(pts[0.0]) + (mz // 2) * len(pts[0.5]))  # planes z > 0 only: mz planes in (0, pi / 2)
            if G <= cnt <= 1.04 * G:
                score = abs(np.log(mz / (2.0 * mu)))
                if best is None or score < best[0]:
                    best = (score, mu, mz, pts)
    _, mu, mz, pts = best
    out = []
    for k in range(mz):
        th = (k + 0.5) / mz * (np.pi / 2)  # angles of the planes z > 0
        z = np.cos(th)
        P = pts[0.0 if k % 2 == 0 else 0.5]
        out += [[u, v, z] for u, v in P]
    out = np.array(out)
    if len(out) > G:  # drop the points with the smallest weight guess: the ones nearest to the centre of the fundamental domain
        c = out.mean(0)
        out = out[np.argsort(-np.linalg.norm(out - c, axis=1))[:G]]
    return out


def solve(n, N, offset, max_nfev=300, verbose=0, ordered=False, init=None):
    B = C.Basis("prism", n, check_ortho=n <= 30)
    G = max(1, (N - 3) // 6)
    if init is not None:
        G = (len(init) - 3) // 4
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
        """Chunked: the full Jacobian over all basis functions and node coordinates would need gigabytes at high degree."""
        X, W = expand(x)
        g = x[:3 * G].reshape(G, 3)
        Ne = len(W)
        out = np.zeros((int(even.sum()), npar))
        step = 240
        for a0 in range(0, 6 * G, step):
            a1 = min(a0 + step, 6 * G)
            Xc = X[a0:a1]
            dphi = []
            for c in range(3):
                Z = Xc.astype(complex)
                Z[:, c] += 1e-30j
                dphi.append(B(Z).imag[:, even] / 1e-30)
            phi = B(Xc)[:, even]
            for j in range(a1 - a0):
                r = a0 + j
                i, k, s_ = r // 6, (r % 6) // 2, r % 2
                u, v = g[i, 0], g[i, 1]
                D0 = np.array([[1 - v, -u], [0.0, 1.0]])
                D = np.zeros((3, 3)); D[:2, :2] = IMG[k] @ D0; D[2, 2] = 1.0 if s_ == 0 else -1.0
                dn = np.stack([dphi[c][j] for c in range(3)], 1) * W[r]  # (K, 3)
                out[:, 3 * i:3 * i + 3] += dn @ D
                out[:, 3 * G + i] += phi[j]
        r0 = 6 * G
        for r, (cz, wcol) in ((r0, (1.0, 4 * G + 1)), (r0 + 1, (-1.0, 4 * G + 1)), (r0 + 2, (0.0, 4 * G + 2))):
            Z = X[r:r + 1].astype(complex)
            Z[:, 2] += 1e-30j
            dz = B(Z).imag[0, even] / 1e-30
            out[:, wcol] += B(X[r:r + 1])[0, even]
            if cz:
                out[:, 4 * G] += cz * dz * W[r]
        return out

    wv = C.VOL["prism"] / (6 * G + 3)
    if ordered:
        H[:G] = lattice_start(G)
    x0 = np.r_[H[:G].ravel(), np.full(G, wv), H[G, 2], 2 * wv, wv]
    if init is not None:
        x0 = init
    lo = np.zeros(npar)
    hi = np.r_[np.ones(3 * G), np.full(G, np.inf), 1.0, np.inf, np.inf]
    r = least_squares(res, x0, jac=jac, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev, tr_solver="lsmr" if n > 30 else "exact", verbose=verbose)
    X, W = expand(r.x)
    solve.last = r.x
    return X, W, float(np.abs(C.residual(B, X, W)).max())


def reduce_orbits(n, x, log=print):
    """Remove the general orbit of smallest weight (several at a time, halved when the warm solve fails) while the
    moment equations stay solvable with positive weights inside the prism."""
    k = 4
    while True:
        G = (len(x) - 3) // 4
        ok = False
        while k >= 1 and not ok and G - k >= 1:
            drop = set(np.argsort(x[3 * G:4 * G])[:k].tolist())
            keep = [i for i in range(G) if i not in drop]
            x0 = np.r_[x[:3 * G].reshape(G, 3)[keep].ravel(), x[3 * G:4 * G][keep], x[4 * G:]]
            t0 = time.time()
            try:
                X, W, err = solve(n, 6 * len(keep) + 3, 0, max_nfev=60, init=x0)
                ok = err < 1e-13 and W.min() > 0 and C.margin("prism", X) >= -1e-12
            except Exception:
                ok = False
            log("  drop %d orbits -> %d nodes: %s (%.0f s)" % (k, 6 * len(keep) + 3, "ok" if ok else "fail", time.time() - t0))
            if ok:
                x = solve.last
            else:
                k //= 2
        if not ok:
            return x
        k = min(k * 2, 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("degree", type=int)
    ap.add_argument("points", type=int)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--ordered", action="store_true", help="ordered angle lattice start instead of Halton")
    ap.add_argument("--reduce", action="store_true", help="remove orbits before writing the rule")
    ap.add_argument("--out")
    a = ap.parse_args()
    for k in range(a.attempts):
        t = time.time()
        X, W, err = solve(a.degree, a.points, k * a.points, verbose=2 if a.degree > 30 else 0, ordered=a.ordered)
        N = len(W)
        print("degree %d N %d attempt %d residual %.2e min w %.3e margin %.2e (%.0f s)" % (
            a.degree, N, k, err, W.min(), C.margin("prism", X), time.time() - t), flush=True)
        if err < 1e-13 and W.min() > 0 and C.margin("prism", X) >= -1e-12:
            if a.reduce:
                xr = reduce_orbits(a.degree, solve.last)
                X, W, err = solve(a.degree, 0, 0, init=xr)
                N = len(W)
                print('reduced to %d nodes' % N, flush=True)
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
