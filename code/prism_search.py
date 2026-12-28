"""Deterministic search for positive interior cubature rules on the triangular prism (triangle x [-1,1]).

For a degree n and node count N the start is a Halton point set in the prism (triangle by stick breaking, z in
[-1,1]) with equal weights, shifted by a fixed offset per attempt.  The moment system is solved with bounded
least squares (code/cubature_atlas.py, orthonormal Dubiner x Legendre basis).  A solution is written as a rule
file (--out) only if all weights are positive and all nodes lie in the closed prism.

Usage: python code/prism_search.py DEGREE N [--attempts K] [--out DIR]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from atlas_kernels import compiled
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import cubature_atlas as C

FAMILY = "minimal_pointcount_for_degree_n_PI"


def _duffy_jacobian(J, Q):
    for i in range(len(Q)):
        u, v = Q[i, 0], Q[i, 1]
        for r in range(J.shape[0]):
            x, y, z = J[r, 3*i], J[r, 3*i+1], J[r, 3*i+2]
            J[r, 3*i] = x * (1-v)
            J[r, 3*i+1] = -x*u + y
            J[r, 3*i+2] = 2*z


def _mirror_jacobian(J, pr, sg, out):
    P, S = len(pr), len(sg)
    N = 2*P+S
    for i in range(P):
        u, v = pr[i, 0], pr[i, 1]
        for r in range(J.shape[0]):
            xp, yp, zp = J[r, 3*i], J[r, 3*i+1], J[r, 3*i+2]
            xm, ym, zm = J[r, 3*(P+i)], J[r, 3*(P+i)+1], J[r, 3*(P+i)+2]
            out[r, 3*i] = xp*(1-v) + xm*(1-v)
            out[r, 3*i+1] = (-u*xp + yp) + (-u*xm + ym)
            out[r, 3*i+2] = zp-zm
            out[r, 3*P+i] = J[r, 3*N+i] + J[r, 3*N+P+i]
    for j in range(S):
        k = 2*P+j
        u, v = sg[j, 0], sg[j, 1]
        for r in range(J.shape[0]):
            x, y = J[r, 3*k], J[r, 3*k+1]
            out[r, 4*P+3*j] = x*(1-v)
            out[r, 4*P+3*j+1] = -u*x+y
            out[r, 4*P+3*j+2] = J[r, 3*N+k]


_duffy_jacobian_fast = compiled(_duffy_jacobian)
_mirror_jacobian_fast = compiled(_mirror_jacobian)


def collapse_jacobian(J, Q):
    if _duffy_jacobian_fast is not None and len(Q):
        _duffy_jacobian_fast(J, Q)
        return J
    for i in range(len(Q)):
        u, v = Q[i, 0], Q[i, 1]
        D = np.array([[1-v, -u, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
        J[:, 3*i:3*i+3] = J[:, 3*i:3*i+3] @ D
    return J


def mirror_jacobian(J, pr, sg):
    P, S = len(pr), len(sg)
    N = 2*P+S
    out = np.zeros((J.shape[0], 4*P+3*S))
    if _mirror_jacobian_fast is not None:
        _mirror_jacobian_fast(J, pr, sg, out)
        return out
    for i in range(P):
        u, v = pr[i, 0], pr[i, 1]
        for k, sgn in ((i, 1.0), (P+i, -1.0)):
            D = np.array([[1-v, -u, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, sgn]])
            out[:, 3*i:3*i+3] += J[:, 3*k:3*k+3] @ D
            out[:, 3*P+i] += J[:, 3*N+k]
    for j in range(S):
        k = 2*P+j
        u, v = sg[j, 0], sg[j, 1]
        D = np.array([[1-v, -u], [0.0, 1.0], [0.0, 0.0]])
        out[:, 4*P+3*j:4*P+3*j+2] = J[:, 3*k:3*k+3] @ D
        out[:, 4*P+3*j+2] = J[:, 3*N+k]
    return out


def halton(count, d, offset):
    primes = [2, 3, 5, 7][:d]
    out = np.zeros((count, d))
    for c, p in enumerate(primes):
        for i in range(count):
            f, x, j = 1.0, 0.0, i + 1 + offset
            while j > 0:
                f /= p
                x += f * (j % p)
                j //= p
            out[i, c] = x
    return out


def start(N, offset):
    H = halton(N, 3, offset)
    return 0.05 + 0.9 * H


def solve(n, N, offset, max_nfev=300, init=None):
    """Bounded trust-region least squares in the collapsed parameters (u, v, t) in [0, 1]^3 (x = u (1 - v), y = v, z = 2 t - 1)
    and the weights w >= 0, with the complex-step Jacobian; the start is a Halton set in the prism."""
    B = C.Basis("prism", n)
    Q0 = start(N, offset)

    def split(x):
        return x[:3 * N].reshape(N, 3), x[3 * N:]

    def res(x):
        Q, W = split(x)
        return C.residual(B, C.duffy("prism", Q), W)

    def jac(x):
        Q, W = split(x)
        X = C.duffy("prism", Q)
        J = C.jacobian(B, X, W)
        return collapse_jacobian(J, Q)

    x0 = np.r_[Q0.ravel(), np.full(N, C.VOL["prism"] / N)]
    if init is not None:
        x0 = np.r_[init[0].ravel(), init[1]]
    lo = np.r_[np.zeros(3 * N), np.zeros(N)]
    hi = np.r_[np.ones(3 * N), np.full(N, np.inf)]
    r = least_squares(res, x0, jac=jac, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev)
    Q, W = split(r.x)
    X = C.duffy("prism", Q)
    return X, W, float(np.abs(C.residual(B, X, W)).max())


def solve_z2(n, N, offset, max_nfev=300, init=None):
    """Same search with the mirror symmetry z -> -z: P = N // 2 mirrored pairs (u, v, t), x = u (1 - v), y = v, z = +-t,
    and N % 2 nodes on the plane z = 0 (parameters u, v).  Unknowns per pair: 3 + weight."""
    B = C.Basis("prism", n)
    P, S = N // 2, N % 2
    if init is not None:
        P, S = len(init[0]), len(init[2])
        N = 2 * P + S
    H = 0.05 + 0.9 * halton(P + S, 3, offset)
    even = np.array([t[-1] % 2 == 0 for t in B.idx])  # the odd moments in z vanish for a mirror symmetric rule
    npar = 4 * P + 3 * S

    def expand(x):
        pr = x[:3 * P].reshape(P, 3)
        wp = x[3 * P:4 * P]
        sg = x[4 * P:].reshape(S, 3)  # u, v, w
        Q = np.zeros((N, 3))
        Q[:P] = pr
        Q[P:2 * P] = pr
        Q[P:2 * P, 2] *= -1
        W = np.r_[wp, wp, sg[:, 2]]
        Qs = np.c_[sg[:, :2], np.zeros(S)]
        Q[2 * P:] = Qs
        X = np.c_[Q[:, 0] * (1 - Q[:, 1]), Q[:, 1], Q[:, 2]]
        return X, W

    def res(x):
        X, W = expand(x)
        return C.residual(B, X, W)[even]

    def jac(x):
        X, W = expand(x)
        pr = x[:3 * P].reshape(P, 3)
        sg = x[4 * P:].reshape(S, 3)
        J = C.jacobian(B, X, W)[even]
        return mirror_jacobian(J, pr, sg)

    wv = C.VOL["prism"] / N
    x0 = np.r_[H[:P].ravel(), np.full(P, wv), np.c_[H[P:, :2], np.full(S, wv)].ravel()]
    if init is not None:
        x0 = np.r_[init[0].ravel(), init[1], init[2].ravel()]
    lo = np.zeros(npar)
    hi = np.r_[np.ones(3 * P + 0), np.full(P, np.inf), np.tile([1, 1, np.inf], S)]
    r = least_squares(res, x0, jac=jac, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev)
    X, W = expand(r.x)
    solve_z2.last = (r.x[:3 * P].reshape(P, 3), r.x[3 * P:4 * P], r.x[4 * P:].reshape(S, 3))
    return X, W, float(np.abs(C.residual(B, X, W)).max())


def to_collapsed(X):
    """Inverse of the Duffy map of the prism: (x, y, z) -> (u, v, t)."""
    y = X[:, 1]
    return np.c_[np.clip(X[:, 0] / np.maximum(1 - y, 1e-300), 0, 1), y, (X[:, 2] + 1) / 2]


def reduce_rule(n, X, W, tries=6):
    """Node reduction: remove the node of smallest weight, or merge the closest pair, and re-solve from the remaining
    nodes; repeat while that succeeds.  Deterministic: candidates are ordered by weight / distance."""
    while True:
        N = len(W)
        order = list(np.argsort(W)[:tries])
        D = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(N) * 1e9
        pairs = [np.unravel_index(k, D.shape) for k in np.argsort(D, axis=None)[:2 * tries:2]]
        cands = [("drop", int(i), None) for i in order] + [("merge", int(i), int(j)) for i, j in pairs]
        for kind, i, j in cands:
            keep = [k for k in range(N) if k != i and (kind == "drop" or k != j)]
            Xn, Wn = X[keep].copy(), W[keep].copy()
            if kind == "merge":
                w = W[i] + W[j]
                Xn = np.r_[Xn, ((W[i] * X[i] + W[j] * X[j]) / w)[None]]
                Wn = np.r_[Wn, w]
            Q = to_collapsed(Xn)
            try:
                X2, W2, err = solve(n, len(Wn), 0, max_nfev=200, init=(Q, Wn))
            except Exception:
                continue
            if err < 1e-13 and W2.min() > 0 and C.margin("prism", X2) >= -1e-12:
                print("  reduced %d -> %d (%s)" % (N, len(W2), kind), flush=True)
                X, W = X2, W2
                break
        else:
            return X, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("degree", type=int)
    ap.add_argument("points", type=int)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--z2", action="store_true", help="mirror symmetry z -> -z")
    ap.add_argument("--reduce", action="store_true", help="try node reduction before writing the rule")
    ap.add_argument("--out")
    a = ap.parse_args()
    a.start_points = a.points
    for k in range(a.attempts):
        t = time.time()
        X, W, err = (solve_z2 if a.z2 else solve)(a.degree, a.points, k * a.points)
        print("degree %d N %d attempt %d residual %.2e min w %.3e margin %.2e (%.0f s)" % (
            a.degree, a.points, k, err, W.min(), C.margin("prism", X), time.time() - t), flush=True)
        if err < 1e-13 and W.min() > 0 and C.margin("prism", X) >= -1e-12:
            if a.reduce:
                X, W = reduce_rule(a.degree, X, W)
                a.points = len(W)
                a.reduced = True
            if a.out:
                os.makedirs(a.out, exist_ok=True)
                rid = "CA-W3-%02d-%d-PI-MPC" % (a.degree, a.points)
                rule = {"id": rid, "family": FAMILY, "domain": "prism", "dimension": 3, "degree": a.degree,
                        "points": a.points, "quality": "PI", "origin": "found",
                        "method": "Bounded least squares from a Halton start in the prism%s (attempt %d)%s." % (", mirror symmetry z -> -z" if a.z2 else "", k, ", then node reduction" if a.reduce else ""),
                        "author": "Claude (AI-assisted)",
                        "reproduce": {"script": "code/prism_search.py", "seed": None,
                                      "command": "python code/prism_search.py %d %d --attempts %d%s%s --out results" % (a.degree, a.start_points, a.attempts, " --z2" if a.z2 else "", " --reduce" if a.reduce else "")},
                        "nodes": [[float(v) for v in p] for p in X], "weights": [float(w) for w in W]}
                from rule_io import write_rule
                write_rule(os.path.join(a.out, rid + ".json"), rule)
            return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
