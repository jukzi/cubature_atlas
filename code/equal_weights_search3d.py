"""Search 3D rules whose nodes all carry exactly the same weight (family equal_weights): cube and tetrahedron.

Only the node positions are unknowns; every weight is volume / N.  Orthonormal bases: Legendre products on the
cube [-1,1]^3, Dubiner (homogeneous polynomial form) on the tetrahedron with vertices 0, e1, e2, e3.
The residual is the mean of every non-constant basis function over the nodes.  Derivatives by complex step.

Nodes are kept inside the domain by angle coordinates: cube x = sin(t); tetrahedron barycentric b = s^2 / |s|^2.
The cube rule is centrally symmetric (pairs +-p, optionally the centre), the tetrahedron rule has no symmetry.
The start is deterministic: the first Halton points (cube), their fold into the simplex (tetrahedron).
For one degree N is raised from the counting bound until the Levenberg-Marquardt solve converges.

Usage:
    python code/equal_weights_search3d.py cube --degree 6 --out /tmp/eqw
    python code/equal_weights_search3d.py tetra --degree 6 --out /tmp/eqw
"""

import argparse
import math
import os
import sys
import time

import numpy as np
from tensor_moment_kernels import tensor_rows,tensor_rows_fast
from simplex_fixed_kernels import tetra_raw as native_tetra_raw,tetra_raw_fast
from atlas_kernels import legendre as legendre_tables
from scipy.optimize import least_squares
from scipy.stats import qmc

TAG = "EQW"
H = 1e-30


# ------------------------------------------------------------------ bases

def legendre_all(x, n):
    """Orthonormal (normalised measure) Legendre values sqrt(2a+1) P_a(x), a = 0..n; x may be complex."""
    return list(legendre_tables(x, n, derivative=False, measure=1))


def cube_exponents(n, even_only):
    ex = [(a, b, c) for a in range(n + 1) for b in range(n + 1 - a) for c in range(n + 1 - a - b) if a + b + c > 0]
    if even_only:
        ex = [e for e in ex if sum(e) % 2 == 0]
    return ex


def cube_basis(X, n, ex):
    L = [legendre_all(X[:, d], n) for d in range(3)]
    if tensor_rows_fast is not None:
        return tensor_rows(np.asarray(L),ex)
    return np.array([L[0][a] * L[1][b] * L[2][c] for a, b, c in ex])  # (K, npts)


def jacobi_hom(i_alpha, u, v, nmax):
    """Homogeneous Jacobi v^n P_n^{(alpha,0)}(u/v), n = 0..nmax."""
    al = float(i_alpha)
    out = [np.ones_like(u)]
    if nmax >= 1:
        out.append(((al + 1) * v + (al + 2) * (u - v) / 2))
    for n in range(1, nmax):
        a1 = 2 * (n + 1) * (n + al + 1) * (2 * n + al)
        a2 = (2 * n + al + 1) * al * al
        a3 = (2 * n + al) * (2 * n + al + 1) * (2 * n + al + 2)
        a4 = 2 * (n + al) * n * (2 * n + al + 2)
        out.append(((a2 * v + a3 * u) * out[n] - a4 * v * v * out[n - 1]) / a1)
    return out


def tetra_raw(X, n):
    """Unnormalised Dubiner functions (i, j, k), i+j+k <= n, at points X (complex allowed)."""
    if tetra_raw_fast is not None and np.asarray(X).dtype.kind in "fc":
        raw=native_tetra_raw(X,n)
        return {key:row for key,row in zip(((i,j,k) for i in range(n+1) for j in range(n-i+1) for k in range(n-i-j+1)),raw)}
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    v1 = 1 - y - z
    u1 = 2 * x - v1
    v2 = 1 - z
    u2 = 2 * y - v2
    w = 2 * z - 1
    q = jacobi_hom(0, u1, v1, n)
    res = {}
    for i in range(n + 1):
        r2 = jacobi_hom(2 * i + 1, u2, v2, n - i)
        for j in range(n - i + 1):
            base = q[i] * r2[j]
            # P_k^{(2i+2j+2,0)}(w) times nothing homogeneous: plain Jacobi in w
            pk = jacobi_hom(2 * i + 2 * j + 2, w, np.ones_like(w), n - i - j)
            for k in range(n - i - j + 1):
                res[(i, j, k)] = base * pk[k]
    return res


_NORM = {}


def tetra_norms(n):
    """Column normalisation so that the mean over the tetrahedron of each function squared is 1."""
    if n in _NORM:
        return _NORM[n]
    m = n + 2
    g, wg = np.polynomial.legendre.leggauss(m)
    g = (g + 1) / 2
    wg = wg / 2
    P = []
    Wt = []
    for a in range(m):
        for b in range(m):
            for c in range(m):
                # x = a1 (1-b1)(1-c1), y = b1 (1-c1), z = c1 ; jacobian (1-b1)(1-c1)^2
                A, B, C = g[a], g[b], g[c]
                P.append((A * (1 - B) * (1 - C), B * (1 - C), C))
                Wt.append(wg[a] * wg[b] * wg[c] * (1 - B) * (1 - C) ** 2)
    P = np.array(P)
    Wt = np.array(Wt)
    Wt = Wt / Wt.sum()
    raw = tetra_raw(P, n)
    keys = sorted(raw)
    norms = {k: math.sqrt(float(np.sum(Wt * raw[k] ** 2))) for k in keys}
    _NORM[n] = norms
    return norms


def tetra_keys(n):
    return [k for k in sorted(tetra_norms(n)) if k != (0, 0, 0)]


def tetra_basis(X, n, keys):
    raw = tetra_raw(X, n)
    nm = tetra_norms(n)
    return np.array([raw[k] / nm[k] for k in keys])


# ------------------------------------------------------------------ cube problem

class CubeProblem:
    def __init__(self, n, N):
        self.n, self.N = n, N
        self.centre = N % 2
        self.m = N // 2
        self.ex = cube_exponents(n, True)

    def start(self):
        pts = qmc.Halton(d=3, scramble=False).random(self.m + 1)[1:]
        return np.arcsin(2 * pts - 1).ravel()

    def nodes(self, t):
        return np.sin(t.reshape(-1, 3))

    def resid_jac(self, t, jac=True):
        T = t.reshape(-1, 3)
        X = np.sin(T)
        n, N = self.n, self.N
        phi = cube_basis(X, n, self.ex)
        r = 2 * phi.sum(axis=1)
        if self.centre:
            r = r + cube_basis(np.zeros((1, 3)), n, self.ex)[:, 0]
        r = r / N
        if not jac:
            return r
        J = np.zeros((len(self.ex), 3 * self.m))
        for d in range(3):
            Xc = X.astype(complex)
            Xc[:, d] += 1j * H
            dphi = cube_basis(Xc, n, self.ex).imag / H
            J[:, d::3] = 2 * dphi * np.cos(T[:, d]) / N
        return r, J


# ------------------------------------------------------------------ tetra problem

class TetraProblem:
    def __init__(self, n, N):
        self.n, self.N = n, N
        self.keys = tetra_keys(n)

    def start(self):
        u = qmc.Halton(d=3, scramble=False).random(self.N + 1)[1:]
        u.sort(axis=1)
        pts = np.stack([u[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 1]], axis=1)
        b = np.concatenate([1 - pts.sum(axis=1, keepdims=True), pts], axis=1)
        return np.sqrt(np.clip(b, 1e-6, None)).ravel()

    @staticmethod
    def bary(s):
        S = s.reshape(-1, 4)
        sq = S * S
        return sq / sq.sum(axis=1, keepdims=True)

    def nodes(self, s):
        return self.bary(s)[:, 1:]

    def resid_jac(self, s, jac=True):
        S = s.reshape(-1, 4)
        sq = S * S
        tot = sq.sum(axis=1, keepdims=True)
        B = sq / tot
        X = B[:, 1:]
        N = self.N
        phi = tetra_basis(X, self.n, self.keys)
        r = phi.sum(axis=1) / N
        if not jac:
            return r
        dphi = []
        for d in range(3):
            Xc = X.astype(complex)
            Xc[:, d] += 1j * H
            dphi.append(tetra_basis(Xc, self.n, self.keys).imag / H)
        J = np.zeros((len(self.keys), 4 * N))
        for c in range(4):
            # db_a/ds_c for a = 1..3
            for d in range(3):
                a = d + 1
                db = -sq[:, a] * 2 * S[:, c] / tot[:, 0] ** 2
                if a == c:
                    db = db + 2 * S[:, a] / tot[:, 0]
                J[:, c::4] += dphi[d] * db[None, :] / N
        return r, J


# ------------------------------------------------------------------ solve

def solve(prob, x0, max_nfev=60, log=None):
    """Trust-region least squares; returns (x, max residual)."""
    res = least_squares(lambda x: prob.resid_jac(x, False), x0, jac=lambda x: prob.resid_jac(x)[1],
                        method="trf", tr_solver="exact", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev,
                        x_scale=1.0)
    x = res.x
    for _ in range(4):  # Gauss-Newton polish, minimal norm step
        r, J = prob.resid_jac(x)
        if np.abs(r).max() < 1e-15:
            break
        x = x - np.linalg.lstsq(J, r, rcond=None)[0]
    r = prob.resid_jac(x, False)
    return x, float(np.abs(r).max())


def dof_bound(domain, n):
    if domain == "cube":
        eq = len(cube_exponents(n, True))
        return max(1, int(math.ceil(2 * eq / 3)))
    return max(1, int(math.ceil((math.comb(n + 3, 3) - 1) / 3)))


def make(domain, n, N):
    return CubeProblem(n, N) if domain == "cube" else TetraProblem(n, N)


def find_min(domain, n, n_start=None, n_max=None, log=print, max_nfev=60):
    """Raise N from the counting bound in steps of about 3 %, then bisect back to the smallest converging N."""
    lo = n_start or dof_bound(domain, n)
    n_max = n_max or 4 * lo + 20
    best = None

    def attempt(N):
        prob = make(domain, n, N)
        if domain == "cube" and not prob.ex:
            return prob, np.zeros(0), 0.0 if N == 1 else 1.0
        t0 = time.time()
        x, res = solve(prob, prob.start(), max_nfev=max_nfev)
        log("%s degree %d N %d residual %.2e (%.1fs)" % (domain, n, N, res, time.time() - t0))
        return prob, x, res

    N = lo
    fail = lo - 1
    while N <= n_max:
        prob, x, res = attempt(N)
        if res < 1e-14:
            best = (N, prob, x)
            break
        fail = N
        N += max(1, N // 33)
    if best is None:
        return None, None
    for M in range(fail + 1, best[0]):
        prob, x, res = attempt(M)
        if res < 1e-14:
            best = (M, prob, x)
            break
    return best[1], best[2]


def rule_record(domain, n, nodes, command):
    N = len(nodes)
    vol = 8.0 if domain == "cube" else 1.0 / 6.0
    w = vol / N
    if domain == "cube":
        inside = np.abs(nodes).max() <= 1
    else:
        inside = nodes.min() >= 0 and nodes.sum(axis=1).max() <= 1
    q = "PI" if inside else "PO"
    return {
        "id": "CA-%s-%02d-%d-%s-%s" % ("C3" if domain == "cube" else "T3", n, N, q, TAG),
        "family": "equal_weights", "domain": domain, "dimension": 3, "degree": n, "points": N, "quality": q,
        "symmetry": "none", "origin": "found", "author": "Claude (AI-assisted)", "status": "numerical",
        "method": "Levenberg-Marquardt on the orthonormal moment equations, equal weights, deterministic Halton start, N raised until convergence",
        "reproduce": {"script": "code/equal_weights_search3d.py", "seed": 0, "command": command},
        "nodes": [list(map(float, p)) for p in nodes], "weights": [w] * N,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("domain", choices=["cube", "tetra"])
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--max-points", type=int, default=None)
    ap.add_argument("--max-nfev", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob, x = find_min(a.domain, a.degree, a.start, a.max_points, max_nfev=a.max_nfev)
    if prob is None:
        print("no rule found")
        return 1
    nodes = prob.nodes(x)
    if a.domain == "cube":
        nodes = np.concatenate([nodes, -nodes] + ([np.zeros((1, 3))] if prob.centre else []))
    cmd = "python code/equal_weights_search3d.py %s --degree %d --out rules/atlas/asym/equal_weights/%s" % (a.domain, a.degree, a.domain)
    rec = rule_record(a.domain, a.degree, nodes, cmd)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    from rule_io import write_rule
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, rec["id"] + ".json")
    write_rule(path, rec)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
