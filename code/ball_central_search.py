"""Centrally symmetric cubature rules on the unit ball B^3 for high degrees (node reduction by Gauss-Newton).

Nodes come in pairs +-x with equal weights, so only the even-parity polynomials of degree <= n-1 (n odd) resp. n (n even)
are conditions.  Start: shells at the Gauss-Jacobi radii (weight r^2), shell j (from the outside) carries a Lebedev-Laikov
rule of degree n-2j (at least 3), one point of each antipodal pair.  The equations are written in products of Legendre
polynomials P_a(x) P_b(y) P_c(z) (exact moments by rational arithmetic), a step is the damped minimum-norm Gauss-Newton
step in all unknowns (positions and weights).  Then the pair of the smallest weight is removed and the system is solved
again, until it fails; the last solution with positive weights and all nodes inside the ball is written.

    python code/ball_central_search.py --degree 25 --out DIR [--shells M] [--target N]

The way a rule was found does not have to be reproducible bit by bit; this file shows the idea.
"""
import argparse
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from tensor_moment_kernels import ball_pair,ball_pair_fast,tensor_rows,tensor_rows_fast
from atlas_kernels import legendre as legendre_tables, repulsion


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))
VOLUME = 4.0 * math.pi / 3.0


def dfact(k):
    r = 1
    while k > 1:
        r *= k
        k -= 2
    return r


def legendre_coeffs(N):
    """exact monomial coefficients of P_0..P_N"""
    P = [[Fraction(1)], [Fraction(0), Fraction(1)]]
    for n in range(1, N):
        a, b = P[n], P[n - 1]
        c = [Fraction(0)] * (n + 2)
        for i, v in enumerate(a):
            c[i + 1] += v * Fraction(2 * n + 1, n + 1)
        for i, v in enumerate(b):
            c[i] -= v * Fraction(n, n + 1)
        P.append(c)
    return P[: N + 1]


def basis(deg):
    """(a, b, c) with a + b + c even, <= deg"""
    return [(a, b, c) for a in range(deg + 1) for b in range(deg + 1 - a) for c in range(deg + 1 - a - b) if (a + b + c) % 2 == 0]


def exact_targets(B, deg):
    """normalised integrals (1/V) of P_a(x)P_b(y)P_c(z) over the ball"""
    P = legendre_coeffs(deg)
    mom = {}

    def m(e):
        if any(x % 2 for x in e):
            return Fraction(0)
        if e not in mom:
            k = sum(e)
            mom[e] = Fraction(3 * dfact(e[0] - 1) * dfact(e[1] - 1) * dfact(e[2] - 1), (k + 3) * dfact(k + 1))
        return mom[e]

    out = []
    for a, b, c in B:
        s = Fraction(0)
        for i, ca in enumerate(P[a]):
            if ca == 0:
                continue
            for j, cb in enumerate(P[b]):
                if cb == 0:
                    continue
                for k, cc in enumerate(P[c]):
                    if cc and (i % 2 == 0) and (j % 2 == 0) and (k % 2 == 0):
                        s += ca * cb * cc * m((i, j, k))
        out.append(float(s))
    return np.array(out)


def leg_eval(t, deg):
    """P_0..P_deg and derivatives at t (array), shapes (deg+1, len)"""
    return legendre_tables(t, deg, stable=True)


class System:
    def __init__(self, deg):
        self.deg = deg
        self.B = basis(deg)
        self.t = exact_targets(self.B, deg)
        self.ia = np.array([b[0] for b in self.B])
        self.ib = np.array([b[1] for b in self.B])
        self.ic = np.array([b[2] for b in self.B])
        self.indices=np.asarray(self.B,dtype=np.int64)

    def residual_jac(self, X, w, jac=True):
        """X (P,3) one node per pair, w (P,) weights of each node (a pair carries 2w).  sum_i 2 w_i phi(x_i) = t"""
        d = self.deg
        Px, Dx = leg_eval(X[:, 0], d)
        Py, Dy = leg_eval(X[:, 1], d)
        Pz, Dz = leg_eval(X[:, 2], d)
        if ball_pair_fast is not None:
            F,J=ball_pair(np.array([Px,Py,Pz]),np.array([Dx,Dy,Dz]),self.indices,w,jac)
            r=F@(2*w)-self.t
            return (r,J) if jac else r
        F = Px[self.ia] * Py[self.ib] * Pz[self.ic]  # (K,P)
        r = F @ (2 * w) - self.t
        if not jac:
            return r
        J = np.empty((len(self.B), 4 * len(w)))
        n = len(w)
        J[:, :n] = Dx[self.ia] * Py[self.ib] * Pz[self.ic] * (2 * w)
        J[:, n:2 * n] = Px[self.ia] * Dy[self.ib] * Pz[self.ic] * (2 * w)
        J[:, 2 * n:3 * n] = Px[self.ia] * Py[self.ib] * Dz[self.ic] * (2 * w)
        J[:, 3 * n:] = 2 * F
        return r, J


def solve(sysm, X, w, iters=400, tol=1e-14, log=None):
    """Levenberg-type minimum-norm Gauss-Newton in the nodes and in v with w = v^2 (the weights stay positive)"""
    n = len(w)
    v = np.sqrt(np.abs(w))
    lam = 1e-6

    def evalj(X, v, jac=True):
        if not jac:
            return sysm.residual_jac(X, v * v, jac=False)
        r, J = sysm.residual_jac(X, v * v)
        J[:, 3 * n:] *= 2 * v
        return r, J

    r, J = evalj(X, v)
    f = float(r @ r)
    for it in range(iters):
        G = J @ J.T
        while True:
            try:
                y = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), r)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            step = -J.T @ y
            Xn = X + step[: 3 * n].reshape(3, n).T
            vn = v + step[3 * n:]
            rn = evalj(Xn, vn, jac=False)
            fn = float(rn @ rn)
            if fn < f:
                X, v, f = Xn, vn, fn
                lam = max(lam / 5, 1e-14)
                break
            lam *= 8
            if lam > 1e3:
                return X, v * v, f
        r, J = evalj(X, v)
        if log:
            log(it, f, lam)
        if f < tol ** 2:
            break
    return X, v * v, f


def start(deg, shells, product=False):
    from scipy.integrate import lebedev_rule
    from scipy.special import roots_jacobi
    # Gauss-Jacobi in t = r^2 with weight t^(1/2): use r = (1-s)/2 with weight (1-s)^2 for simplicity
    s, ws = roots_jacobi(shells, 2, 0)
    r = (1 - s) / 2
    wr = ws / ws.sum()
    order = np.argsort(-r)
    r, wr = r[order], wr[order]
    avail = list(range(3, 132, 2)) + []
    X, W = [], []
    for j in range(shells):
        want = deg if product else max(3, deg - 2 * j)
        for o in avail:
            if o >= want:
                break
        try:
            x, w = lebedev_rule(o)
        except Exception:
            x, w = lebedev_rule(max(a for a in avail if a < o))
        x = x.T
        w = w / w.sum()
        keep = [i for i in range(len(x)) if tuple(np.sign(np.round(x[i], 12))[np.nonzero(np.round(x[i], 12))[0][0]:][:1]) == (1.0,)]
        X.append(x[keep] * r[j])
        W.append(w[keep] * 2 * wr[j] / 2)
    X = np.vstack(X)
    W = np.concatenate(W)
    W = W / (2 * W.sum())
    return X, W


def s3_start(deg, factor, steps=400, seed=1):
    """uniform points on the upper half of S^3 (Riesz energy, images under x -> -x and w -> -w), projected into the ball"""
    Z = math.ceil(math.comb(deg + 3, 3) / 4)
    P = max(2, int(round(factor * Z / 2)))
    rng = np.random.default_rng(seed)
    Q = rng.normal(size=(P, 4))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    group = [np.array(g) for g in ([1, 1, 1, 1], [-1, -1, -1, 1], [1, 1, 1, -1], [-1, -1, -1, -1])]
    step = 0.05 / math.sqrt(P)
    for _ in range(steps):
        imgs = [Q * g for g in group]
        A = np.vstack(imgs)
        # Images already occur in A. Summing the same force again with
        # all four signs would cancel every component.
        if repulsion is not None and P >= 32:
            grad = repulsion(Q, A)
        else:
            diff = Q[:, None, :] - A[None, :, :]
            d2 = np.maximum((diff ** 2).sum(-1), 1e-12)
            np.fill_diagonal(d2, np.inf)
            grad = np.einsum("ij,ijk->ik", d2 ** (-2.5), diff)
        grad -= (grad * Q).sum(1, keepdims=True) * Q
        gn = np.linalg.norm(grad, axis=1, keepdims=True)
        Q = Q + step * grad / (gn.mean() + 1e-30)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        step *= 0.995
    Q[:, 3] = np.abs(Q[:, 3])
    X = Q[:, :3]
    w = np.sqrt(np.maximum(1 - (X ** 2).sum(1), 1e-3))
    w = w / (2 * w.sum())
    return X, w


class ScaledSystem(System):
    """Precondition the exact Legendre equations using uniform ball samples."""

    def __init__(self, degree):
        super().__init__(degree)
        # Projecting a uniform point on S^4 onto three axes gives uniform
        # volume on B^3. Only the preconditioner uses these samples.
        rng = np.random.default_rng(42)
        points = rng.normal(size=(5 * len(self.B), 5))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        a, b, c = [leg_eval(t, degree)[0] for t in points[:, :3].T]
        values = tensor_rows(np.array([a,b,c]),self.indices) if tensor_rows_fast is not None else a[self.ia] * b[self.ib] * c[self.ic]
        gram = values @ values.T / len(points)
        self.scale = np.linalg.inv(np.linalg.cholesky(gram))

    def residual_jac(self, X, w, jac=True):
        result = super().residual_jac(X, w, jac)
        if jac:
            return self.scale @ result[0], self.scale @ result[1]
        return self.scale @ result


def mapped_fit(system, points, weights, steps=220):
    """Fit one representative per antipodal pair, with positive squared weights."""
    from scipy.linalg import cho_factor, cho_solve

    count = len(weights)
    p = points / np.sqrt(np.maximum(1 - (points*points).sum(1, keepdims=True), 0.001))
    v = np.sqrt(weights)
    damping = 1e-4
    for _ in range(steps):
        # The map x = p / sqrt(1 + |p|^2) keeps iterates inside the ball.
        scale = 1 / np.sqrt(1 + (p*p).sum(1))
        x = p * scale[:, None]
        r, jac = system.residual_jac(x, v*v)
        cost = r @ r
        if cost < 1e-28:
            break
        # Apply dx/dp = scale * (I - x x^T) to each node's three columns.
        grad = jac[:, :3*count].reshape(len(r), 3, count)
        grad -= np.einsum("mdn,nd->mn", grad, x)[:, None, :] * x.T
        grad *= scale
        jac[:, 3*count:] *= 2*v
        normal = jac @ jac.T
        while damping < 1e5:
            factor = cho_factor(normal + damping*np.eye(len(r)))
            step = -jac.T @ cho_solve(factor, r)
            q = p + step[:3*count].reshape(3, count).T
            u = v + step[3*count:]
            z = q / np.sqrt(1 + (q*q).sum(1, keepdims=True))
            trial = system.residual_jac(z, u*u, False)
            if trial @ trial < cost:
                p, v = q, u
                damping = max(1e-15, damping/4)
                break
            damping *= 5
        else:
            break
    return p / np.sqrt(1 + (p*p).sum(1, keepdims=True)), v*v


def adaptive_pairs(degree, estimate, tries, seed):
    """Grow until a fit succeeds. Refit after deleting low-mass pairs."""
    from build_atlas import moment_residual
    from scipy.spatial.distance import pdist

    system = ScaledSystem(degree-1)
    pairs = max(math.ceil(estimate/2), math.ceil(len(system.B)/4))
    reference = math.ceil(math.comb(degree+3, 3)/4)

    def attempt(x, w):
        x, w = mapped_fit(system, x, w)
        full = np.vstack([x, -x])
        mass = np.tile(w, 2) * VOLUME
        error = moment_residual("ball", degree, full, mass)
        print(f"ball {degree} MPC {len(full)}: moment residual {error:.3e}", flush=True)
        if error < 1e-12 and w.min() > 0 and pdist(full).min() > 1e-5:
            return x, w

    for trial in range(tries):
        start = s3_start(degree, 2*pairs/reference, steps=160, seed=seed+trial)
        best = attempt(*start)
        if best:
            break
        pairs = math.ceil(pairs*1.05)
    else:
        return
    while best:
        x, w = best
        yield np.vstack([x, -x]), np.tile(w, 2)*VOLUME
        best = None
        for index in np.argsort(w)[:tries]:
            best = attempt(np.delete(x, index, 0), np.delete(w, index))
            if best:
                break


def write_rule(path, X, w, deg):
    P = np.vstack([X, -X])
    wt = np.concatenate([w, w]) * VOLUME
    nodes = [[float(a) for a in p] + [float(q)] for p, q in zip(P, wt)]
    Path(path).write_text(json.dumps({"degree": deg, "nodes": nodes}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shells", type=int, default=0)
    ap.add_argument("--product", action="store_true", help="start from the exact product rule (Lebedev of degree n on every shell)")
    ap.add_argument("--s3", type=float, default=0, help="start: points uniform on the upper half of S^3 projected into the ball, factor times Z nodes")
    ap.add_argument("--target", type=int, default=0, help="stop reducing at this node count")
    ap.add_argument("--chunk", type=float, default=0.03, help="fraction of pairs removed per step")
    a = ap.parse_args()
    deg = a.degree
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shells = a.shells or (((deg + 2) // 2) if a.product else (deg // 2 + 1))
    t0 = time.time()
    sysm = System(deg - 1 if deg % 2 else deg)  # even-parity conditions up to degree n (even) or n-1 (odd)
    print("equations", len(sysm.B), "setup %.1fs" % (time.time() - t0), flush=True)
    X, w = s3_start(deg, a.s3) if a.s3 else start(deg, shells, a.product)
    print("start pairs", len(w), "nodes", 2 * len(w), flush=True)
    X, w, f = solve(sysm, X, w)
    print("solve start: res %.2e" % math.sqrt(f), flush=True)
    best = None
    chunk = a.chunk
    cur = (X, w, f)

    def good(X, w, f):
        return math.sqrt(f) < 1e-12 and (w > 0).all() and (np.linalg.norm(X, axis=1) <= 1 + 1e-12).all()

    if good(*cur):
        best = (X.copy(), w.copy())
    while best is not None:
        Xb, wb = best
        write_rule(out / ("ball_%d_%d.json" % (deg, 2 * len(wb))), Xb, wb, deg)
        print("pairs %d nodes %d  t=%.0fs" % (len(wb), 2 * len(wb), time.time() - t0), flush=True)
        if a.target and 2 * len(wb) <= a.target:
            break
        order = np.argsort(wb)
        found = False
        k = max(1, int(len(wb) * chunk))
        while not found:
            tries = [order[:k]] if k > 1 else [[order[c]] for c in range(min(12, len(order)))]
            for rem in tries:
                keep = np.setdiff1d(np.arange(len(wb)), rem)
                X, w = Xb[keep], wb[keep] / (2 * wb[keep].sum())
                X, w, f = solve(sysm, X, w)
                if good(X, w, f):
                    best = (X.copy(), w.copy())
                    found = True
                    break
            if not found:
                if k == 1:
                    break
                k = max(1, k // 2)
        if not found:
            break
    print("best nodes", 2 * len(best[1]) if best else None)


if __name__ == "__main__":
    main()
