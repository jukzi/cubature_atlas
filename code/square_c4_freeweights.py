"""Square rules with free positive weights and C4 (rotation) symmetry for high degrees.

Orbit = 4 nodes (x,y), (-y,x), (-x,-y), (y,-x) with x = cos t1, y = cos t2, t1,t2 in (0,pi), weight exp(u).
Equations: orbit sums of the orthonormal Legendre products P_i(x) P_j(y), i <= j, i + j even, i + j <= degree
(the pair (i,i) with i odd vanishes identically). The orbit sum is 2 [P_i(x) P_j(y) + (-1)^i P_i(y) P_j(x)].
Levenberg-Marquardt in dual form  step = -J^T (J J^T + lambda S)^-1 r  with J J^T accumulated over orbit blocks.
Start: the angle lattice with m angles per axis (m even, N = m^2 nodes), weights proportional to sin t1 sin t2.

  python square_c4_freeweights.py --degree 151 --m 64 --out DIR
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import scipy.linalg as sla


def tables(x, d):
    n = len(x)
    P = np.empty((d + 1, n))
    D = np.empty((d + 1, n))
    P[0] = 1
    D[0] = 0
    P[1] = x
    D[1] = 1
    for k in range(1, d):
        P[k + 1] = ((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1)
        D[k + 1] = ((2 * k + 1) * (P[k] + x * D[k]) - k * D[k - 1]) / (k + 1)
    s = np.sqrt((2 * np.arange(d + 1) + 1) / 2.0)[:, None]
    return P * s, D * s


class System:
    def __init__(self, d, chunk=300):
        self.d = d
        pr = [(i, j) for i in range(d + 1) for j in range(i, d + 1)
              if (i + j) % 2 == 0 and i + j <= d and (i, j) != (0, 0) and not (i == j and i % 2 == 1)]
        self.I = np.array([p[0] for p in pr])
        self.J = np.array([p[1] for p in pr])
        self.sg = np.where(self.I % 2 == 0, 1.0, -1.0)[:, None]
        self.K = len(pr)
        self.chunk = chunk

    def block(self, t1, t2, w, jac):
        x, y = np.cos(t1), np.cos(t2)
        Px, Dx = tables(x, self.d)
        Py, Dy = tables(y, self.d)
        I, J, s = self.I, self.J, self.sg
        G = 2 * (Px[I] * Py[J] + s * Py[I] * Px[J])
        r = np.concatenate([[2.0 * w.sum()], G @ w])
        if not jac:
            return r
        d1 = 2 * (Dx[I] * Py[J] + s * Py[I] * Dx[J]) * (-np.sin(t1))
        d2 = 2 * (Px[I] * Dy[J] + s * Dy[I] * Px[J]) * (-np.sin(t2))
        z = np.zeros((1, len(w)))
        Jb = np.concatenate([np.vstack([z, w * d1]), np.vstack([z, w * d2]),
                             np.vstack([2.0 * w[None], w * G])], axis=1)
        return r, Jb

    def groups(self, n):
        for s in range(0, n, self.chunk):
            yield s, min(n, s + self.chunk)

    def residual(self, p):
        n = len(p) // 3
        t1, t2, w = p[:n], p[n:2 * n], np.exp(p[2 * n:])
        r = np.zeros(self.K + 1)
        r[0] = -2.0
        for s, e in self.groups(n):
            r += self.block(t1[s:e], t2[s:e], w[s:e], False)
        return r

    def step_data(self, p):
        n = len(p) // 3
        t1, t2, w = p[:n], p[n:2 * n], np.exp(p[2 * n:])
        r = np.zeros(self.K + 1)
        r[0] = -2.0
        M = np.zeros((self.K + 1, self.K + 1))
        for s, e in self.groups(n):
            rb, Jb = self.block(t1[s:e], t2[s:e], w[s:e], True)
            r += rb
            M += Jb @ Jb.T
        return r, M

    def apply_jt(self, p, y):
        n = len(p) // 3
        t1, t2, w = p[:n], p[n:2 * n], np.exp(p[2 * n:])
        out = np.zeros(len(p))
        for s, e in self.groups(n):
            _, Jb = self.block(t1[s:e], t2[s:e], w[s:e], True)
            v = Jb.T @ y
            m = e - s
            out[s:e] += v[:m]
            out[n + s:n + e] += v[m:2 * m]
            out[2 * n + s:2 * n + e] += v[2 * m:]
        return out


def start(m):
    t = (np.arange(m) + 0.5) * np.pi / m
    seen, orb = set(), []
    for k in range(m):
        for l in range(m):
            cyc, a = [], (k, l)
            for _ in range(4):
                cyc.append(a)
                a = (m - 1 - a[1], a[0])
            c = min(cyc)
            if c not in seen:
                seen.add(c)
                orb.append(c)
    t1 = np.array([t[k] for k, l in orb])
    t2 = np.array([t[l] for k, l in orb])
    rho = np.sin(t1) * np.sin(t2)
    return np.concatenate([t1, t2, np.log(rho / rho.sum())])


def fix_mass(p):
    n = len(p) // 3
    p = p.copy()
    p[2 * n:] += math.log(1.0 / float(np.exp(p[2 * n:]).sum()))
    return p


def solve(sysm, p, iters=400, tol=1e-13, ckpt=None):
    p = fix_mass(p)
    r = sysm.residual(p)
    lam = 1e-3
    hist = []
    n = len(p) // 3
    for k in range(iters):
        m = float(np.abs(r).max())
        if m < tol:
            break
        hist.append(m)
        if len(hist) > 150 and m > 0.9 * hist[-100] and m > 1e-10:
            print("stalled", flush=True)
            break
        t0 = time.time()
        r, M = sysm.step_data(p)
        scale = float(np.mean(np.diag(M)))
        ok = False
        for _ in range(25):
            try:
                c = sla.cho_factor(M + lam * scale * np.eye(len(r)), lower=True, check_finite=False)
                y = -sla.cho_solve(c, r, check_finite=False)
            except np.linalg.LinAlgError:
                lam *= 4
                continue
            pn = p + sysm.apply_jt(p, y)
            pn[:2 * n] = np.clip(pn[:2 * n], 1e-4, math.pi - 1e-4)
            pn = fix_mass(pn)
            rn = sysm.residual(pn)
            if rn @ rn < r @ r:
                p, r, ok = pn, rn, True
                lam = max(lam / 4, 1e-12)
                break
            lam *= 4
        print("it %d res %.3e lam %.1e %.1fs" % (k, np.abs(r).max(), lam, time.time() - t0), flush=True)
        if ckpt:
            np.save(ckpt, p)
        if not ok:
            break
    return p, r


def nodes(p):
    n = len(p) // 3
    x, y, w = np.cos(p[:n]), np.cos(p[n:2 * n]), np.exp(p[2 * n:])
    X = np.concatenate([np.c_[x, y], np.c_[-y, x], np.c_[-x, -y], np.c_[y, -x]])
    return X, np.tile(w, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--m", type=int, required=True, help="angles per axis of the start lattice (even), N = m^2")
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    sysm = System(a.degree, a.chunk)
    p = start(a.m)
    n = len(p) // 3
    print("degree", a.degree, "equations", sysm.K + 1, "unknowns", len(p), "nodes", 4 * n, flush=True)
    os.makedirs(a.out, exist_ok=True)
    p, r = solve(sysm, p, a.iters, ckpt=os.path.join(a.out, "ckpt_%d_%d.npy" % (a.degree, a.m)))
    res = float(np.abs(r).max())
    X, w = nodes(p)
    print("final residual", res, "nodes", len(w), "min weight", w.min(), flush=True)
    if res < 1e-12:
        path = os.path.join(a.out, "sq_c4_%d_%d.json" % (a.degree, len(w)))
        json.dump({"degree": a.degree, "nodes": X.tolist(), "weights": w.tolist()}, open(path, "w"))
        print("wrote", path)
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
