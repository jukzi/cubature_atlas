"""Square rules with free positive weights and full D4 symmetry, for very high degrees (hundreds).

Unknowns per orbit: the angles theta1 <= theta2 in (0, pi/2] with x = cos theta (one angle for a diagonal
orbit) and the log of the orbit weight. The equations are the even orthonormal Legendre moments P_i(x) P_j(y),
i <= j both even, i + j <= degree, plus the total mass. Dense Jacobians would need tens of GB, so the
Levenberg-Marquardt step is computed in the dual form
    step = -J^T (J J^T + lambda S)^(-1) r
with J J^T accumulated over blocks of orbits (the matrix is (equations)^2) and one Cholesky solve.
The start is the folded even angle lattice of analysen/theogewichte_2d/sqsym.py, with the lowest-rho orbits
removed until the unknowns just exceed the equations by a given factor; the weights start at 4 rho / S.

  python code/square_d4_freeweights.py --degree 100 --excess 1.15 --out DIR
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
    """Orthonormal-scaled even Legendre polynomials P_0, P_2, .. P_d and derivatives with respect to x."""
    n = len(x)
    P = np.empty((d + 1, n))
    D = np.empty((d + 1, n))
    P[0] = 1
    D[0] = 0
    if d >= 1:
        P[1] = x
        D[1] = 1
    for k in range(1, d):
        P[k + 1] = ((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1)
        D[k + 1] = ((2 * k + 1) * (P[k] + x * D[k]) - k * D[k - 1]) / (k + 1)
    s = np.sqrt((2 * np.arange(d + 1) + 1) / 2.0)[:, None]
    return (P * s)[::2], (D * s)[::2]


class System:
    def __init__(self, d, chunk=400):
        self.d = d
        pr = [(i, j) for i in range(0, d + 1, 2) for j in range(i, d + 1, 2) if i + j <= d and (i, j) != (0, 0)]
        self.I = np.array([p[0] // 2 for p in pr])
        self.J = np.array([p[1] // 2 for p in pr])
        self.K = len(pr)
        self.chunk = chunk

    def _block(self, t1, t2, diag, w, jac):
        """Residual contribution (K + 1 rows) and optionally the Jacobian block of one group of orbits."""
        a, b = np.cos(t1), np.cos(t2)
        Pa, Da = tables(a, self.d)
        Pb, Db = tables(b, self.d)
        I, J = self.I, self.J
        G = 4 * (Pa[I] * Pb[J] + Pa[J] * Pb[I])
        G = np.where(diag[None], 4 * Pa[I] * Pa[J], G)
        c0 = np.where(diag, 2.0, 4.0)  # mass row: sum of P_0 P_0 over the orbit nodes
        r = np.concatenate([[(w * c0).sum()], G @ w])
        if not jac:
            return r
        dG1 = 4 * (Da[I] * (-np.sin(t1)) * Pb[J] + Da[J] * (-np.sin(t1)) * Pb[I])
        dG2 = 4 * (Pa[I] * Db[J] * (-np.sin(t2)) + Pa[J] * Db[I] * (-np.sin(t2)))
        dGd = 4 * (Da[I] * Pa[J] + Pa[I] * Da[J]) * (-np.sin(t1))
        gi = np.where(~diag)[0]
        di = np.where(diag)[0]
        zero = np.zeros((1, len(w)))
        cols = [np.vstack([zero[:, gi], w[gi] * dG1[:, gi]]),
                np.vstack([zero[:, gi], w[gi] * dG2[:, gi]]),
                np.vstack([zero[:, di], w[di] * dGd[:, di]]),
                np.vstack([(w * c0)[None], w * G])]
        return r, np.concatenate(cols, axis=1), (gi, di)

    def gmatrix(self, p, ng, nd):
        """Moment matrix (K + 1, orbits): row 0 is the mass, the other rows the orbit sums of P_i P_j."""
        t1, t2, u, diag = self.unpack(p, ng, nd)
        cols = []
        for s, e in self.groups(ng, nd):
            a, b = np.cos(t1[s:e]), np.cos(t2[s:e])
            Pa, _ = tables(a, self.d)
            Pb, _ = tables(b, self.d)
            I, J = self.I, self.J
            G = 4 * (Pa[I] * Pb[J] + Pa[J] * Pb[I])
            G = np.where(diag[s:e][None], 4 * Pa[I] * Pa[J], G)
            cols.append(np.vstack([np.where(diag[s:e], 2.0, 4.0)[None], G]))
        return np.concatenate(cols, axis=1)

    def groups(self, ng, nd):
        n = ng + nd
        for s in range(0, n, self.chunk):
            yield s, min(n, s + self.chunk)

    def unpack(self, p, ng, nd):
        t1 = np.concatenate([p[:ng], p[2 * ng:2 * ng + nd]])
        t2 = np.concatenate([p[ng:2 * ng], p[2 * ng:2 * ng + nd]])
        u = p[2 * ng + nd:]
        diag = np.concatenate([np.zeros(ng, bool), np.ones(nd, bool)])
        return t1, t2, u, diag

    def residual(self, p, ng, nd):
        t1, t2, u, diag = self.unpack(p, ng, nd)
        w = np.exp(u)
        r = np.zeros(self.K + 1)
        r[0] = -2.0
        for s, e in self.groups(ng, nd):
            r += self._block(t1[s:e], t2[s:e], diag[s:e], w[s:e], False)
        return r

    def step_data(self, p, ng, nd, lam_cb):
        """Residual and J J^T."""
        t1, t2, u, diag = self.unpack(p, ng, nd)
        w = np.exp(u)
        r = np.zeros(self.K + 1)
        r[0] = -2.0
        M = np.zeros((self.K + 1, self.K + 1))
        for s, e in self.groups(ng, nd):
            rb, Jb, _ = self._block(t1[s:e], t2[s:e], diag[s:e], w[s:e], True)
            r += rb
            M += Jb @ Jb.T
        return r, M

    def apply_jt(self, p, ng, nd, y):
        """J^T y in the parameter layout of p."""
        t1, t2, u, diag = self.unpack(p, ng, nd)
        w = np.exp(u)
        out = np.zeros(len(p))
        for s, e in self.groups(ng, nd):
            _, Jb, (gi, di) = self._block(t1[s:e], t2[s:e], diag[s:e], w[s:e], True)
            v = Jb.T @ y
            ngi, ndi = len(gi), len(di)
            gg = gi + s
            dd = di + s - ng  # diag index inside the diag part
            out[gg] += v[:ngi]
            out[ng + gg] += v[ngi:2 * ngi]
            out[2 * ng + dd] += v[2 * ngi:2 * ngi + ndi]
            out[2 * ng + nd + s:2 * ng + nd + e] += v[2 * ngi + ndi:]
        return out


def start(d, K, factor, half=0, edge=0.5):
    """Folded even lattice with the lowest-rho orbits removed until 3 g + 2 h >= factor (K + 1)."""
    target = int(math.ceil(factor * (K + 1)))
    m = 2
    while True:
        h = m // 2
        if half and h == half:
            target = 3 * (h * (h - 1) // 2) + 2 * h  # the full lattice, nothing removed
            break
        if not half and 3 * (h * (h - 1) // 2) + 2 * h >= target:
            break
        m += 2
    t = (np.arange(m // 2) + edge) * np.pi / (m - 1 + 2 * edge)
    orb = [(t[k], t[l], k == l) for k in range(len(t)) for l in range(k, len(t))]
    rho = np.array([math.sin(a) * math.sin(b) for a, b, _ in orb])
    isd = np.array([o[2] for o in orb])
    keep = np.ones(len(orb), bool)
    cost = lambda kp: 3 * (kp & ~isd).sum() + 2 * (kp & isd).sum()
    for o in np.argsort(rho):
        keep[o] = False
        if cost(keep) < target:
            keep[o] = True
            break
    gen = [orb[i] for i in range(len(orb)) if keep[i] and not isd[i]]
    dia = [orb[i] for i in range(len(orb)) if keep[i] and isd[i]]
    mult = np.array([8.0] * len(gen) + [4.0] * len(dia))
    rr = np.array([math.sin(a) * math.sin(b) for a, b, _ in gen + dia])
    w = 4 * rr / (mult * rr).sum()
    p = np.concatenate([[a for a, b, _ in gen], [b for a, b, _ in gen], [a for a, b, _ in dia], np.log(w)])
    return p, len(gen), len(dia)


def presolve_weights(d_low, d, p, ng, nd, log=True):
    """Non-negative least squares for the orbit weights on the moments up to degree d_low."""
    from scipy.optimize import nnls
    low = System(d_low)
    sub = System(d_low)
    # same orbits, the low system only needs its own tables: reuse the angles
    G = low.gmatrix(p, ng, nd)
    b = np.zeros(G.shape[0])
    b[0] = 2.0
    w, rn = nnls(G, b, maxiter=50000)
    floor = 1e-3 * w[w > 0].mean() if (w > 0).any() else 1e-6
    w = np.maximum(w, floor)
    if log:
        print("presolve degree", d_low, "residual", rn, "weights > floor", int((w > floor).sum()), "of", len(w), flush=True)
    p = p.copy()
    p[2 * ng + nd:] = np.log(w)
    return p


def fix_mass(p, ng, nd):
    """Rescale all weights so that the mass equation holds exactly (the equation is linear in the weights)."""
    diag = np.concatenate([np.zeros(ng, bool), np.ones(nd, bool)])
    w = np.exp(p[2 * ng + nd:])
    mass = float((w * np.where(diag, 2.0, 4.0)).sum())
    p = p.copy()
    p[2 * ng + nd:] += math.log(2.0 / mass)
    return p


def solve(sysm, p, ng, nd, iters=400, tol=1e-13, log=True, ckpt=None):
    p = fix_mass(p, ng, nd)
    r = sysm.residual(p, ng, nd)
    lam = 1e-3
    best = float(np.abs(r).max())
    hist = []
    for k in range(iters):
        m = float(np.abs(r).max())
        if m < tol:
            break
        hist.append(m)
        if len(hist) > 150 and m > 0.9 * hist[-100] and m > 1e-10:
            if log:
                print("stalled", flush=True)
            break
        t0 = time.time()
        r, M = sysm.step_data(p, ng, nd, None)
        scale = float(np.mean(np.diag(M)))
        ok = False
        for _ in range(25):
            try:
                c = sla.cho_factor(M + lam * scale * np.eye(len(r)), lower=True, check_finite=False)
                y = -sla.cho_solve(c, r, check_finite=False)
            except np.linalg.LinAlgError:
                lam *= 4
                continue
            st = sysm.apply_jt(p, ng, nd, y)
            pn = p + st
            pn[:2 * ng + nd] = np.clip(pn[:2 * ng + nd], 1e-4, math.pi / 2 - 1e-4)
            pn = fix_mass(pn, ng, nd)
            rn = sysm.residual(pn, ng, nd)
            if rn @ rn < r @ r:
                p, r, ok = pn, rn, True
                lam = max(lam / 4, 1e-12)
                break
            lam *= 4
        if log:
            print("it %d res %.3e lam %.1e %.1fs" % (k, np.abs(r).max(), lam, time.time() - t0), flush=True)
        if ckpt:
            np.save(ckpt, p)
        if not ok:
            break
    return p, r


def nodes(p, ng, nd, sysm):
    t1, t2, u, diag = sysm.unpack(p, ng, nd)
    w = np.exp(u)
    pts, ws = [], []
    for a, b, dd, wo in zip(t1, t2, diag, w):
        x, y = math.cos(a), math.cos(b)
        if dd:
            S = {(sx * x, sy * x) for sx in (1, -1) for sy in (1, -1)}
        else:
            S = {(sx * x, sy * y) for sx in (1, -1) for sy in (1, -1)}
            S |= {(sx * y, sy * x) for sx in (1, -1) for sy in (1, -1)}
        for q in S:
            pts.append(q)
            ws.append(wo)
    return np.array(pts), np.array(ws)


def from_rule(path):
    """Orbit parameters of a stored D4 rule: angles theta1 <= theta2 of (|x|, |y|) and log weights."""
    r = json.load(open(path))
    X = np.array(r["nodes"], dtype=float)
    W = np.array(r["weights"], dtype=float) if "weights" in r else X[:, -1]
    if X.shape[1] == 3:
        W = X[:, 2]
        X = X[:, :2]
    seen = {}
    for (x, y), w in zip(X, W):
        a, b = sorted((abs(x), abs(y)), reverse=True)
        key = (round(a, 9), round(b, 9))
        if key not in seen:
            seen[key] = [a, b, w]
    gen = [v for k, v in seen.items() if abs(k[0] - k[1]) > 1e-9]
    dia = [v for k, v in seen.items() if abs(k[0] - k[1]) <= 1e-9]
    t1 = [math.acos(a) for a, b, w in gen]
    t2 = [math.acos(b) for a, b, w in gen]
    td = [math.acos(a) for a, b, w in dia]
    p = np.concatenate([t1, t2, td, np.log([w for a, b, w in gen] + [w for a, b, w in dia])])
    return p, len(gen), len(dia)


def drop_orbits(p, ng, nd, drop):
    """Remove the orbits with the given indices (generic first, then diagonal) from the parameter vector."""
    keep_g = [i for i in range(ng) if i not in drop]
    keep_d = [i for i in range(nd) if (ng + i) not in drop]
    u = p[2 * ng + nd:]
    q = np.concatenate([p[:ng][keep_g], p[ng:2 * ng][keep_g], p[2 * ng:2 * ng + nd][keep_d],
                        u[keep_g], u[[ng + i for i in keep_d]]])
    return q, len(keep_g), len(keep_d)


def eliminate(sysm, p, ng, nd, target, block, out, degree, iters=150):
    """Remove the orbits of smallest weight in blocks and re-solve; halve the block on failure."""
    best = (p, ng, nd)
    p, r0 = solve(sysm, p, ng, nd, iters=300, log=False)
    print("start re-solved: residual %.2e" % float(np.abs(r0).max()), flush=True)
    while 8 * ng + 4 * nd > target and block >= 1:
        w = np.exp(p[2 * ng + nd:])
        mass = w * np.concatenate([np.full(ng, 8.0), np.full(nd, 4.0)])
        drop = set(int(i) for i in np.argsort(mass)[:block])
        q, g2, d2 = drop_orbits(p, ng, nd, drop)
        q, r = solve(sysm, q, g2, d2, iters=iters, log=False)
        res = float(np.abs(r).max())
        print("nodes %d -> %d (block %d): residual %.2e" % (8 * ng + 4 * nd, 8 * g2 + 4 * d2, block, res), flush=True)
        if res < 1e-12:
            p, ng, nd = q, g2, d2
            best = (p, ng, nd)
            X, ww = nodes(p, ng, nd, sysm)
            json.dump({"degree": degree, "nodes": X.tolist(), "weights": ww.tolist()},
                      open(os.path.join(out, "sq_d4_%d_%d.json" % (degree, len(ww))), "w"))
            np.save(os.path.join(out, "elim_ckpt.npy"), p)
        else:
            block //= 2
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--excess", type=float, default=1.15, help="unknowns / equations of the start")
    ap.add_argument("--presolve", type=int, default=0, help="first solve the weights (NNLS) on the moments up to this degree")
    ap.add_argument("--half", type=int, default=0, help="use the full lattice with this many angles per axis (half the rows)")
    ap.add_argument("--resume", default="", help="checkpoint .npy of an earlier run with the same degree and --half/--excess")
    ap.add_argument("--from-rule", default="", help="start from a stored D4 rule (nodes and weights)")
    ap.add_argument("--target", type=int, default=0, help="with --from-rule: eliminate orbits down to this node count")
    ap.add_argument("--block", type=int, default=8, help="orbits removed per elimination step")
    ap.add_argument("--edge", type=float, default=0.5, help="distance of the first lattice angle to the edge in units of the spacing")
    ap.add_argument("--chunk", type=int, default=400)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    sysm = System(a.degree, a.chunk)
    if a.from_rule:
        p, ng, nd = from_rule(a.from_rule)
        os.makedirs(a.out, exist_ok=True)
        print("rule start: nodes", 8 * ng + 4 * nd, "orbits", ng, nd, "residual", float(np.abs(sysm.residual(p, ng, nd)).max()), flush=True)
        eliminate(sysm, p, ng, nd, a.target, a.block, a.out, a.degree)
        return
    p, ng, nd = start(a.degree, sysm.K, a.excess, a.half, a.edge)
    N = 8 * ng + 4 * nd
    print("degree", a.degree, "equations", sysm.K + 1, "unknowns", len(p), "nodes", N, flush=True)
    if a.resume:
        p = np.load(a.resume)
        print("resumed from", a.resume, "residual", float(np.abs(sysm.residual(p, ng, nd)).max()), flush=True)
    if a.presolve:
        p = presolve_weights(a.presolve, a.degree, p, ng, nd)
    os.makedirs(a.out, exist_ok=True)
    p, r = solve(sysm, p, ng, nd, iters=a.iters, ckpt=os.path.join(a.out, "ckpt_%d_%d.npy" % (a.degree, N)))
    res = float(np.abs(r).max())
    X, w = nodes(p, ng, nd, sysm)
    D = None
    print("final residual", res, "nodes", len(w), "min weight", w.min(), flush=True)
    if res < 1e-12:
        path = os.path.join(a.out, "sq_d4_%d_%d.json" % (a.degree, len(w)))
        json.dump({"degree": a.degree, "nodes": X.tolist(), "weights": w.tolist()}, open(path, "w"))
        print("wrote", path)
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
