"""Node elimination for cubature rules on the sphere S^2 (surface of the unit ball) with central symmetry or without symmetry.

A rule of degree n integrates the spherical harmonics Y_lm, l <= n, exactly: sum_i w_i Y_lm(x_i) = sqrt(4 pi) delta_l0.  With the
central symmetry x -> -x (equal weights) only even l remain and every pair {x, -x} has 3 unknowns (weight, colatitude,
longitude); without symmetry every node has 3 unknowns and all l count.  The number of equations is (n+1)(n+2)/2 resp.
(n+1)^2 (dimension of the polynomials of degree <= n, even ones only), so about (n+1)^2/3 nodes can be expected.

The start is a Womersley design (the symmetric ones are antipodal).  The program removes the pair or node of smallest weight,
re-solves the equations (trust-region least squares with the exact Jacobian of the harmonics) and continues while the rule
stays positive; if the smallest one fails, the next smallest ones are tried.  Deterministic.

    python code/sphere_free_search.py --degree 25 --start ss025.00328 --central --rule-dir DIR
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import sph_harm_y
from sphere_harmonic_kernels import real_rows as native_rows,real_rows_fast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def lm_pairs(n, central):
    return [(l, m) for l in range(0, n + 1, 2 if central else 1) for m in range(l + 1)]


def angles(X):
    return np.arctan2(np.hypot(X[:, 0], X[:, 1]), X[:, 2]), np.arctan2(X[:, 1], X[:, 0])


class Rule:
    def __init__(self, degree, central):
        self.n, self.central = degree, central
        self.lm = lm_pairs(degree, central)
        self.neq = (degree + 1) * (degree + 2) // 2 if central else (degree + 1) ** 2
        if central:
            self.neq = sum(2 * l + 1 for l in range(0, degree + 1, 2))

    def rows(self, th, ph, need_grad):
        """Real matrix of (Re, Im) of Y_lm at the points: (neq, P) and, if requested, the derivatives in theta and phi.

        d/dphi Y_lm = i m Y_lm and d/dtheta Y_lm = m cot(theta) Y_lm + sqrt((l-m)(l+m+1)) exp(-i phi) Y_l,m+1."""
        # The legacy angular derivative formula is only equivalent to
        # the normalized recurrence on the physical colatitude interval.
        # Keep its original extension for unconstrained trial angles.
        if real_rows_fast is not None and np.all((th>=0)&(th<=math.pi)):
            Y,Dt,Dp=native_rows(self.n,self.central,th,ph,need_grad,orthonormal=False)
            return Y,(Dt if need_grad else None),(Dp if need_grad else None)
        P = len(th)
        Y = np.empty((self.neq, P))
        Dt = np.empty((self.neq, P)) if need_grad else None
        Dp = np.empty((self.neq, P)) if need_grad else None
        cot = 1.0 / np.tan(th)
        eph = np.exp(-1j * ph)
        r = 0
        for l in range(0, self.n + 1, 2 if self.central else 1):
            m = np.arange(l + 1)
            y = sph_harm_y(l, m[:, None], th[None, :], ph[None, :])
            if need_grad:
                ynext = np.zeros_like(y)
                if l > 0:
                    ynext[:-1] = y[1:]
                yt = m[:, None] * cot[None] * y + np.sqrt((l - m) * (l + m + 1.0))[:, None] * eph[None] * ynext
                yp = 1j * m[:, None] * y
            for k in range(l + 1):
                for part in ((0, 1) if k else (0,)):
                    f = (lambda z: z.real) if part == 0 else (lambda z: z.imag)
                    Y[r] = f(y[k])
                    if need_grad:
                        Dt[r], Dp[r] = f(yt[k]), f(yp[k])
                    r += 1
        return Y, Dt, Dp

    def split(self, v):
        P = len(v) // 3
        return v[:P], v[P:2 * P], v[2 * P:]

    def fun(self, v):
        w, th, ph = self.split(v)
        Y, _, _ = self.rows(th, ph, False)
        F = Y @ w * (2.0 if self.central else 1.0)
        F[0] -= math.sqrt(4 * math.pi)
        return F

    def jac(self, v):
        w, th, ph = self.split(v)
        Y, Dt, Dp = self.rows(th, ph, True)
        s = 2.0 if self.central else 1.0
        return s * np.hstack([Y, Dt * w, Dp * w])

    def solve(self, v, max_nfev=60, tol=1e-14):
        """Levenberg-Marquardt in the dual form: dx = -J^T (J J^T + lam I)^-1 F (more unknowns than equations is typical)."""
        F = self.fun(v)
        cost = F @ F
        lam = 1e-3
        for it in range(max_nfev):
            if np.abs(F).max() < tol:
                break
            J = self.jac(v)
            A = J @ J.T
            scale = np.trace(A) / len(A)
            while True:
                try:
                    dx = -J.T @ np.linalg.solve(A + lam * scale * np.eye(len(A)), F)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                v1 = v + dx
                F1 = self.fun(v1)
                if F1 @ F1 < cost:
                    v, F, cost = v1, F1, F1 @ F1
                    lam = max(lam / 5, 1e-14)
                    break
                lam *= 5
                if lam > 1e8:
                    return v, F
        return v, F

    def nodes(self, v):
        w, th, ph = self.split(v)
        X = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=1)
        if self.central:
            return np.vstack([X, -X]), np.concatenate([w, w])
        return X, w


def read_points(path):
    return np.loadtxt(path)


def fibonacci_points(count):
    i = np.arange(count) + 0.5
    z = 1 - 2 * i / count
    ph = math.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], axis=1)


def eliminate(degree, X, central, log=print, tries=6, tol=2e-13, checkpoint=None, resume=None):
    rule = Rule(degree, central)
    if central:
        keep = [i for i in range(len(X)) if (X[i, 2] > 1e-12 or (abs(X[i, 2]) <= 1e-12 and (X[i, 1] > 1e-12 or (abs(X[i, 1]) <= 1e-12 and X[i, 0] > 0))))]
        X = X[keep]
    th, ph = angles(X)
    w = np.full(len(X), 4 * math.pi / (len(X) * (2 if central else 1)))
    v = np.concatenate([w, th, ph])
    v, F0 = rule.solve(v)
    log("start: %d nodes, residual %.1e, min weight %.2e" % (len(rule.nodes(v)[1]), np.abs(F0).max(), v[:len(v) // 3].min()))
    if resume is not None and Path(resume).exists():
        v = np.load(resume)
        log("resumed from %s: %d nodes" % (resume, len(rule.nodes(v)[1])))
    best = v
    batch = 1 if rule.neq < 500 else 8
    while True:
        P = len(v) // 3
        if 3 * (P - batch) < rule.neq:
            if batch == 1:
                break
            batch = 1
            continue
        w = v[:P]
        order = np.argsort(w)
        done = False
        for k0 in range(0, tries if batch == 1 else 1):
            drop = set(order[k0:k0 + batch]) if batch > 1 else {order[k0]}
            idx = [i for i in range(P) if i not in drop]
            v1 = np.concatenate([v[:P][idx], v[P:2 * P][idx], v[2 * P:][idx]])
            x1, F1 = rule.solve(v1)
            if np.abs(F1).max() < tol and x1[:len(idx)].min() > 0:
                v = x1
                best = v
                if checkpoint:
                    np.save(checkpoint, v)
                done = True
                log("removed %d: %d nodes, residual %.1e, min weight %.2e" % (len(drop), len(rule.nodes(v)[1]), np.abs(F1).max(), v[:len(idx)].min()))
                if batch > 1:
                    batch = min(batch * 2, 64)
                break
        if not done:
            if batch > 1:
                batch //= 2
                continue
            break
    return rule, best


def write_rule(outdir, degree, X, W, command, central):
    from atlas_symmetry import rule_symmetry_key
    from build_atlas import margin, moment_residual
    from rule_io import dumps_rule
    res = moment_residual("sphere", degree, X, W)
    assert res < 1e-11 and W.min() > 0 and margin("sphere", X) > -1e-12, (res, W.min())
    rule = dict(id="CA-S2-%02d-%d-PI-MPC" % (degree, len(W)), family="minimal_pointcount_for_degree_n_PI", domain="sphere", dimension=3,
                degree=degree, points=len(W), quality="PI", symmetry=rule_symmetry_key(dict(domain="sphere", nodes=X, weights=W)), origin="found",
                author="Claude (AI-assisted)",
                method="Node elimination on the sphere (surface of the ball) from a Womersley design: remove the node (pair) of smallest weight, re-solve the spherical harmonic moment equations by trust-region least squares, repeat while the weights stay positive.",
                reproduce=dict(script="code/sphere_free_search.py", seed=None, command=command), nodes=X.tolist(), weights=W.tolist())
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / (rule["id"] + ".json")
    path.write_text(dumps_rule(rule), encoding="utf8", newline="\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--start", type=Path, help="Womersley point file (rows: x y z)")
    ap.add_argument("--fibonacci", type=int, help="instead of --start: Fibonacci spiral with this many nodes (cold start)")
    ap.add_argument("--central", action="store_true", help="central symmetry: antipodal pairs with equal weights")
    ap.add_argument("--checkpoint", type=Path, help="save the current rule (npy) after each removal; reused on restart")
    ap.add_argument("--rule-dir", type=Path)
    a = ap.parse_args()
    X = fibonacci_points(a.fibonacci) if a.fibonacci else read_points(a.start)
    rule, v = eliminate(a.degree, X, a.central, checkpoint=a.checkpoint, resume=a.checkpoint, log=lambda *s: print(*s, flush=True))
    Xn, Wn = rule.nodes(v)
    print("final: %d nodes" % len(Wn))
    if a.rule_dir:
        write_rule(a.rule_dir, a.degree, Xn, Wn, " ".join(["python"] + sys.argv), a.central)


if __name__ == "__main__":
    main()
