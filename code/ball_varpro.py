"""Variable projection (weights by linear least squares) for centrally symmetric ball rules, positions by Levenberg-Marquardt.

Uses the equations and the start rules of ball_central_search.py.  Unknown: one node per pair (x_i); the weights follow
from the linear least squares problem sum_i 2 w_i phi_k(x_i) = t_k.  Jacobian after Kaufman (the part of the projector
derivative is dropped), rows scaled, damping scaled by the columns.

    python code/ball_varpro.py --degree 17 --s3 1.15 --out DIR
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ball_central_search as bc


class VP:
    def __init__(self, sysm):
        self.s = sysm
        self.scale = None

    def mats(self, X, jac):
        s = self.s
        d = s.deg
        Px, Dx = bc.leg_eval(X[:, 0], d)
        Py, Dy = bc.leg_eval(X[:, 1], d)
        Pz, Dz = bc.leg_eval(X[:, 2], d)
        F = 2 * Px[s.ia] * Py[s.ib] * Pz[s.ic]
        if self.scale is None:
            self.scale = 1.0 / np.maximum(np.linalg.norm(F, axis=1), 1e-300)
        sc = self.scale[:, None]
        A = F * sc
        t = s.t * self.scale
        if not jac:
            return A, t
        D = [2 * Dx[s.ia] * Py[s.ib] * Pz[s.ic] * sc, 2 * Px[s.ia] * Dy[s.ib] * Pz[s.ic] * sc, 2 * Px[s.ia] * Py[s.ib] * Dz[s.ic] * sc]
        return A, t, D

    def eval(self, X, jac=True):
        out = self.mats(X, jac)
        A, t = out[0], out[1]
        w, _ = nnls(A, t, maxiter=50 * A.shape[1])
        r = A @ w - t
        if not jac:
            return r, w
        D = out[2]
        P = len(w)
        J = np.empty((len(t), 3 * P))
        act = w > 0
        Q, _ = np.linalg.qr(A[:, act])
        for c in range(3):
            Dc = D[c] * w
            Dc[:, ~act] = 0
            J[:, c * P:(c + 1) * P] = Dc - Q @ (Q.T @ Dc)
        return r, w, J


def lm(vp, X, iters=300, log=None):
    P = len(X)
    r, w, J = vp.eval(X)
    f = float(r @ r)
    lam = 1e-3
    for it in range(iters):
        g = J.T @ r
        H = J.T @ J
        dg = np.maximum(np.diag(H), 1e-12)
        while True:
            try:
                step = -np.linalg.solve(H + lam * np.diag(dg), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            Xn = X + step.reshape(3, P).T
            nr = np.linalg.norm(Xn, axis=1, keepdims=True)
            Xn = Xn / np.maximum(nr, 1.0)
            rn, wn = vp.eval(Xn, jac=False)
            fn = float(rn @ rn)
            if fn < f:
                X, f = Xn, fn
                lam = max(lam / 4, 1e-12)
                break
            lam *= 6
            if lam > 1e8:
                r, w, J = vp.eval(X)
                return X, w, f
        r, w, J = vp.eval(X)
        if log and it % 10 == 0:
            log(it, f, lam, float(w.min()))
        if f < 1e-26:
            break
    return X, w, f


def spiral_start(deg, factor):
    """shells at the Gauss-Jacobi radii (weight r^2), on each a Fibonacci spiral on the upper half sphere, the number of nodes per shell proportional to its radial weight"""
    from scipy.special import roots_jacobi
    Z = math.ceil(math.comb(deg + 3, 3) / 4)
    m = (deg + 2) // 2
    s, ws = roots_jacobi(m, 2, 0)
    r = (1 - s) / 2
    ws = ws / ws.sum()
    pairs = factor * Z / 2
    X = []
    for rj, wj in zip(r, ws):
        n = max(1, int(round(pairs * wj)))
        i = np.arange(n) + 0.5
        z = 1 - i / n
        ph = i * math.pi * (3 - math.sqrt(5)) * 2
        rho = np.sqrt(np.maximum(0, 1 - z * z))
        X.append(rj * np.stack([rho * np.cos(ph), rho * np.sin(ph), z], axis=1))
    return np.vstack(X)


def grid_start(deg, factor):
    """grid in the angle coordinates u = lon/pi in [0, 1) (one of each antipodal pair), v = lat/(pi/2), w = 2r - 1"""
    Z = math.ceil(math.comb(deg + 3, 3) / 4)
    pairs = factor * Z / 2
    best = None
    for nu in range(2, 30):
        for nv in range(2, 40):
            for nw in range(2, 40):
                c = nu * nv * nw
                err = abs(c - pairs) / pairs + 0.02 * (abs(nv - 2 * nu) + abs(nw - 2 * nu))
                if best is None or err < best[0]:
                    best = (err, nu, nv, nw)
    _, nu, nv, nw = best
    X = []
    for i in range(nu):
        for j in range(nv):
            for k in range(nw):
                u = (i + 0.5) / nu
                v = -1 + 2 * (j + 0.5) / nv
                w = -1 + 2 * (k + 0.5) / nw
                lo, la, r = u * math.pi, v * math.pi / 2, (w + 1) / 2
                X.append([r * math.cos(la) * math.cos(lo), r * math.cos(la) * math.sin(lo), r * math.sin(la)])
    return np.array(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--s3", type=float, default=1.15)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spiral", type=float, default=0, help="start: Fibonacci spirals on Gauss-Jacobi shells, factor times Z nodes")
    ap.add_argument("--grid", type=float, default=0, help="start: grid in angle coordinates, factor times Z nodes")
    ap.add_argument("--chunk", type=float, default=0.05)
    ap.add_argument("--target", type=int, default=0)
    ap.add_argument("--start-iters", dest="start_iters", type=int, default=3000)
    ap.add_argument("--iters", type=int, default=300)
    a = ap.parse_args()
    deg = a.degree
    sysm = bc.System(deg - 1 if deg % 2 else deg)
    vp = VP(sysm)
    X = grid_start(deg, a.grid) if a.grid else spiral_start(deg, a.spiral) if a.spiral else bc.s3_start(deg, a.s3)[0]
    t0 = time.time()
    log = lambda it, f, lam, wm: print("it %d res %.2e lam %.1e wmin %.2e t=%.0fs" % (it, math.sqrt(f), lam, wm, time.time() - t0), flush=True)
    X, w, f = lm(vp, X, a.start_iters, log)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def ok(X, w, f):
        return math.sqrt(f) < 1e-11 and np.linalg.norm(X, axis=1).max() <= 1 + 1e-12

    best = None
    if ok(X, w, f):
        keep = w > 0
        best = (X[keep], w[keep])
    frac = a.chunk
    while best is not None:
        Xb, wb = best
        print("nodes %d (pairs %d) t=%.0fs" % (2 * len(wb), len(wb), time.time() - t0), flush=True)
        bc.write_rule(out / ("ball_%d_%d.json" % (deg, 2 * len(wb))), Xb, wb / (2 * wb.sum()) * 1.0, deg)
        if a.target and 2 * len(wb) <= a.target:
            break
        found = False
        k = max(1, int(len(wb) * frac))
        while not found:
            order = np.argsort(wb)
            tries = [order[:k]] if k > 1 else [[order[c]] for c in range(min(6, len(order)))]
            for rem in tries:
                keep = np.setdiff1d(np.arange(len(wb)), rem)
                Xn, wn, fn = lm(vp, Xb[keep].copy(), a.iters)
                if ok(Xn, wn, fn):
                    best = (Xn[wn > 0], wn[wn > 0])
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
