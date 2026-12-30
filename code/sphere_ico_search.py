"""Cubature rules on the sphere S^2 (surface of the ball) invariant under a rotation group: the icosahedral group I (60 turns) or the octahedral group O (24 turns, signed permutation matrices; the interval proof of tools/verify_sphere.py handles O, not I).

Nodes form orbits of I: generic orbits have 60 nodes and 3 unknowns (weight and two angles of one representative), the three
special orbits (12 vertices, 20 face centres, 30 edge midpoints) only a weight.  The equations are the spherical harmonic
moments of degree <= n; with symmetry only dim(invariants) of them are independent (171 at n = 100), so about 20 nodes per
equation: the node count is close to the counting estimate (n+1)^2/3 and the system stays small.  Start: representatives
spread by minimising the Riesz energy of their orbits, then Levenberg-Marquardt on weights and angles (exact Jacobian), then
orbits of smallest weight are removed one at a time.  Deterministic.

    python code/sphere_ico_search.py --degree 50 --orbits 16 --rule-dir DIR --checkpoint FILE.npy
"""
import argparse
import math
import time
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import sph_harm_y

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def rotation(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def icosahedral_group():
    phi = (1 + 5 ** 0.5) / 2
    gens = [rotation((0, 1, phi), 2 * math.pi / 5), rotation((1, 1, 1), 2 * math.pi / 3)]
    els = [np.eye(3)]
    frontier = [np.eye(3)]
    while frontier:
        new = []
        for g in frontier:
            for h in gens:
                m = h @ g
                if not any(np.allclose(m, e, atol=1e-9) for e in els):
                    els.append(m)
                    new.append(m)
        frontier = new
    assert len(els) == 60
    return np.array(els)


def unique(P):
    out = []
    for p in P:
        if not any(np.allclose(p, q, atol=1e-9) for q in out):
            out.append(p)
    return np.array(out)


def octahedral_group():
    import itertools
    els = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            for i in range(3):
                m[i, perm[i]] = sg[i]
            if np.linalg.det(m) > 0:
                els.append(m)
    assert len(els) == 24
    return np.array(els)


def special_orbits_oct(G):
    out = []
    for s in ([1.0, 0, 0], [1.0, 1, 1], [1.0, 1, 0]):
        s = np.array(s) / np.linalg.norm(s)
        out.append(unique(np.einsum("gij,j->gi", G, s)))
    return out


def special_orbits(G):
    phi = (1 + 5 ** 0.5) / 2
    v = unique(np.einsum("gij,j->gi", G, np.array([0, 1, phi]) / np.linalg.norm([0, 1, phi])))
    f = unique(np.einsum("gij,j->gi", G, np.array([1, 1, 1.0]) / math.sqrt(3)))
    d = np.linalg.norm(v[None] - v[:, None], axis=2)
    dm = np.min(d[d > 1e-9])
    mids = [(v[i] + v[j]) / np.linalg.norm(v[i] + v[j]) for i in range(len(v)) for j in range(i + 1, len(v)) if abs(d[i, j] - dm) < 1e-9]
    return [v, f, unique(np.array(mids))]


class Problem:
    def __init__(self, degree, group="I"):
        self.n = degree
        if group == "O":
            self.G = octahedral_group()
            self.special = special_orbits_oct(self.G)
        else:
            self.G = icosahedral_group()
            self.special = special_orbits(self.G)
        self.neq = (degree + 1) ** 2
        self.sel = None          # selected rows (l, m, part); None = all rows
        self.rows_all = [(l, m, 0) for l in range(degree + 1) for m in range(l + 1)] if False else [r for l in range(degree + 1) for r in [(l, m, 0) for m in range(l + 1)] + [(l, m, 1) for m in range(1, l + 1)]]

    def harm(self, X, grad):
        if self.sel is not None:
            return self.harm_sel(X, grad)
        th = np.arccos(np.clip(X[:, 2], -1, 1))
        ph = np.arctan2(X[:, 1], X[:, 0])
        P = len(X)
        Y = np.empty((self.neq, P))
        Dt = Dp = None
        if grad:
            Dt = np.empty((self.neq, P))
            Dp = np.empty((self.neq, P))
            cot = 1.0 / np.tan(th)
            eph = np.exp(-1j * ph)
        r = 0
        for l in range(self.n + 1):
            m = np.arange(l + 1)
            y = sph_harm_y(l, m[:, None], th[None, :], ph[None, :])
            if grad:
                yn = np.zeros_like(y)
                yn[:-1] = y[1:]
                yt = m[:, None] * cot[None] * y + np.sqrt((l - m) * (l + m + 1.0))[:, None] * eph[None] * yn
                yp = 1j * m[:, None] * y
            Y[r:r + l + 1] = y.real
            if grad:
                Dt[r:r + l + 1] = yt.real
                Dp[r:r + l + 1] = yp.real
            r += l + 1
            if l:
                Y[r:r + l] = y[1:].imag
                if grad:
                    Dt[r:r + l] = yt[1:].imag
                    Dp[r:r + l] = yp[1:].imag
                r += l
        return Y, Dt, Dp, th, ph

    def harm_sel(self, X, grad):
        th = np.arccos(np.clip(X[:, 2], -1, 1))
        ph = np.arctan2(X[:, 1], X[:, 0])
        lm = np.array(self.sel)
        l, m, part = lm[:, 0:1], lm[:, 1:2], lm[:, 2:3]
        y = sph_harm_y(l, m, th[None], ph[None])
        Y = np.where(part == 0, y.real, y.imag)
        if not grad:
            return Y, None, None, th, ph
        yn = sph_harm_y(l, m + 1, th[None], ph[None])
        yn = np.where(m + 1 <= l, yn, 0)
        yt = m * (1.0 / np.tan(th))[None] * y + np.sqrt((l - m) * (l + m + 1.0)) * np.exp(-1j * ph)[None] * yn
        yp = 1j * m * y
        return Y, np.where(part == 0, yt.real, yt.imag), np.where(part == 0, yp.real, yp.imag), th, ph

    def select_rows(self, v, K, extra=2.0):
        """Choose rows (pivoted QR of the Jacobian) that span the invariant equations.  For the octahedral group only
        the orders m divisible by 4 can be invariant (turn by 90 degrees about z); the candidates are restricted to them."""
        from scipy.linalg import qr
        if len(self.G) == 24:
            cand = [i for i, (l, m, part) in enumerate(self.rows_all) if m % 4 == 0]
        else:
            cand = list(range(len(self.rows_all)))
        self.sel_idx = cand
        self.sel = [self.rows_all[i] for i in cand]
        self.neq = len(self.sel)
        F, J = self.eval(v, K, True)
        Q, R, piv = qr(J.T, mode="economic", pivoting=True)
        d = np.abs(np.diag(R))
        rank = int((d > 1e-10 * d[0]).sum())
        keep = sorted(piv[:min(len(piv), int(math.ceil(rank * extra)) + 5)])
        self.sel_idx = [cand[i] for i in keep]
        self.sel = [self.rows_all[i] for i in self.sel_idx]
        self.neq = len(self.sel)
        return rank

    def add_rows(self, resid, count=200):
        """Add the rows with the largest violation of the full system."""
        order = [i for i in np.argsort(-np.abs(resid)) if i not in set(self.sel_idx)][:count]
        self.sel_idx = sorted(self.sel_idx + [int(i) for i in order])
        self.sel = [self.rows_all[i] for i in self.sel_idx]
        self.neq = len(self.sel)

    def full_residual(self, v, K):
        if getattr(self, "inv", False):
            return self.eval_inv(v, K, False)
        sel, neq = self.sel, self.neq
        self.sel, self.neq = None, (self.n + 1) ** 2
        F = self.eval(v, K, False)
        self.sel, self.neq = sel, neq
        return F

    def unpack(self, v, K):
        return v[:K], v[K:2 * K], v[2 * K:3 * K], v[3 * K:]

    def images(self, t, p):
        x = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=1)
        return np.einsum("gij,kj->kgi", self.G, x)

    def use_invariants(self):
        """Octahedral group only: equations as O-invariant combinations of the real harmonics (one row per invariant),
        evaluated at the K orbit representatives only.  Exactly equivalent to the full system."""
        from scipy.sparse import block_diag, csr_matrix
        rot = rotation(np.array([1.0, 1.0, 1.0]), 2 * math.pi / 3)
        blocks, cand, self.inv_rows = [], [], []
        for l in range(self.n + 1):
            idx = [i for i, (ll, m, part) in enumerate(self.rows_all) if ll == l]
            sub = [i for i in idx if self.rows_all[i][1] % 4 == 0]
            N = 3 * (2 * l + 1) + 10
            k = np.arange(N) + 0.5
            z = 1 - 2 * k / N
            ph = math.pi * (1 + 5 ** 0.5) * k
            X = np.stack([np.sqrt(1 - z * z) * np.cos(ph), np.sqrt(1 - z * z) * np.sin(ph), z], axis=1)
            sv = self.sel, self.neq
            self.sel, self.neq = None, None
            ll_rows = [self.rows_all[i] for i in idx]
            def ev(P):
                th = np.arccos(np.clip(P[:, 2], -1, 1)); phh = np.arctan2(P[:, 1], P[:, 0])
                lm = np.array(ll_rows)
                y = sph_harm_y(lm[:, 0:1], lm[:, 1:2], th[None], phh[None])
                return np.where(lm[:, 2:3] == 0, y.real, y.imag)
            self.sel, self.neq = sv
            Y = ev(X)
            Yr = ev(X @ rot.T)
            D = Yr @ np.linalg.pinv(Y)
            pos = [idx.index(i) for i in sub]
            A = (D - np.eye(len(idx)))[pos, :]
            U, sg, _ = np.linalg.svd(A, full_matrices=True)
            nul = U[:, len(sg):] if False else U[:, [j for j in range(len(pos)) if j >= len(sg) or sg[j] < 1e-8]]
            blocks.append(csr_matrix(nul.T))
            cand += sub
            self.inv_rows += [(l, j) for j in range(nul.shape[1])]
        self.Cmat = block_diag(blocks, format="csr")
        self.cand_rows = [self.rows_all[i] for i in cand]
        self.neq = self.Cmat.shape[0]
        self.inv = True
        self.sel = None
        return self.neq

    def fast_rows(self, th, ph, jac):
        """Rows (l, m divisible by 4, re/im) of the real harmonics and their theta/phi derivatives by the three-term
        recursion in l (normalised associated Legendre functions), vectorised over the points; same order as cand_rows."""
        n = self.n
        x, sn = np.cos(th), np.sin(th)
        P = len(th)
        ms = np.arange(0, n + 1, 4)
        mf = ms.astype(float)[:, None]
        c = np.empty(len(ms))
        pr_, mm = 1.0, 0
        for i, m in enumerate(ms):
            while mm < m:
                mm += 1
                pr_ *= (2 * mm - 1) / (2 * mm)
            c[i] = math.sqrt((2 * m + 1) / (4 * math.pi) * pr_)
        with np.errstate(under="ignore"):
            start = c[:, None] * sn[None] ** ms[:, None]          # Ybar_mm
        cp, sp_ = np.cos(ms[:, None] * ph[None]), np.sin(ms[:, None] * ph[None])
        ym1 = ym2 = np.zeros((len(ms), P))
        Y, Dt, Dp = [], [], []
        for l in range(n + 1):
            if l == 0:
                y = np.zeros((len(ms), P))
            else:
                a = np.sqrt((4.0 * l * l - 1) / np.maximum(l * l - mf ** 2, 1e-300))
                bb = np.sqrt(np.maximum((l - 1.0) ** 2 - mf ** 2, 0) / (4.0 * (l - 1) ** 2 - 1)) if l > 1 else np.zeros_like(mf)
                y = a * (x[None] * ym1 - bb * ym2)
            nm = l // 4 + 1
            if l % 4 == 0:
                y[l // 4] = start[l // 4]
            y[nm:] = 0.0
            if jac:
                if l == 0:
                    dy = np.zeros_like(y)
                else:
                    f = np.sqrt((2.0 * l + 1) / (2.0 * l - 1) * np.maximum(l * l - mf ** 2, 0))
                    dy = (l * x[None] * y - f * ym1) / sn[None]
                    dy[nm:] = 0.0
            Y.append(np.vstack([y[:nm] * cp[:nm], y[1:nm] * sp_[1:nm]]))
            if jac:
                Dt.append(np.vstack([dy[:nm] * cp[:nm], dy[1:nm] * sp_[1:nm]]))
                Dp.append(np.vstack([-mf[:nm] * y[:nm] * sp_[:nm], mf[1:nm] * y[1:nm] * cp[1:nm]]))
            ym2, ym1 = ym1, y
        Yc = np.vstack(Y)
        return (Yc, np.vstack(Dt), np.vstack(Dp)) if jac else (Yc, None, None)

    def eval_inv(self, v, K, jac):
        w, t, p, ws = self.unpack(v, K)
        ng = len(self.G)
        th, ph = t, p
        lm = np.array(self.cand_rows)
        l, m, part = lm[:, 0:1], lm[:, 1:2], lm[:, 2:3]
        Y, Dt0, Dp0 = self.fast_rows(th, ph, jac)
        E = self.Cmat @ Y
        F = ng * (E @ w)
        sp = []
        for s, wsk in zip(self.special, ws):
            T = np.arccos(np.clip(s[:, 2], -1, 1)); P = np.arctan2(s[:, 1], s[:, 0])
            ys = sph_harm_y(l, m, T[None], P[None])
            c = self.Cmat @ np.where(part == 0, ys.real, ys.imag).sum(axis=1)
            F = F + c * wsk
            sp.append(c)
        F[0] -= math.sqrt(4 * math.pi)
        if not jac:
            return F
        Dt = self.Cmat @ Dt0
        Dp = self.Cmat @ Dp0
        J = np.hstack([ng * E, ng * Dt * w[None], ng * Dp * w[None], np.stack(sp, axis=1) if sp else np.zeros((self.neq, 0))])
        return F, J

    def eval(self, v, K, jac):
        if getattr(self, "inv", False):
            return self.eval_inv(v, K, jac)
        if self.sel is not None and len(self.sel) * K * len(self.G) > 3e7:
            return self.eval_chunked(v, K, jac)
        return self.eval_block(v, K, jac)

    def eval_chunked(self, v, K, jac):
        full = self.sel
        step = max(50, int(2e7 // (K * len(self.G))))
        Fs, Js = [], []
        try:
            for a in range(0, len(full), step):
                self.sel = full[a:a + step]
                self.neq = len(self.sel)
                out = self.eval_block(v, K, jac)
                if jac:
                    Fs.append(out[0])
                    Js.append(out[1])
                else:
                    Fs.append(out)
        finally:
            self.sel = full
            self.neq = len(full)
        F = np.concatenate(Fs)
        return (F, np.vstack(Js)) if jac else F

    def eval_block(self, v, K, jac):
        w, t, p, ws = self.unpack(v, K)
        ng = len(self.G)
        imgs = self.images(t, p)
        Y, Dt, Dp, th2, ph2 = self.harm(imgs.reshape(-1, 3), jac)
        Yk = Y.reshape(self.neq, K, ng)
        Ysum = Yk.sum(axis=2)
        F = Ysum @ w
        if self.sel is not None and self.sel[0] == (0, 0, 0):
            pass
        sp = []
        for s, wsk in zip(self.special, ws):
            c = self.harm(s, False)[0].sum(axis=1)
            F = F + c * wsk
            sp.append(c)
        for j, row in enumerate(self.sel if self.sel is not None else [(0, 0, 0)]):
            if row == (0, 0, 0):
                F[j] -= math.sqrt(4 * math.pi)
        if not jac:
            return F
        et = np.stack([np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t)], axis=1)
        ep = np.stack([-np.sin(t) * np.sin(p), np.sin(t) * np.cos(p), np.zeros(K)], axis=1)
        eT = np.stack([np.cos(th2) * np.cos(ph2), np.cos(th2) * np.sin(ph2), -np.sin(th2)], axis=1).reshape(K, ng, 3)
        eP = np.stack([-np.sin(ph2), np.cos(ph2), np.zeros_like(ph2)], axis=1).reshape(K, ng, 3)
        s2 = np.sin(th2).reshape(K, ng)
        Dt = Dt.reshape(self.neq, K, ng)
        Dp = Dp.reshape(self.neq, K, ng)
        cols = []
        for tv in (et, ep):
            tg = np.einsum("gij,kj->kgi", self.G, tv)
            a = np.einsum("kgi,kgi->kg", tg, eT)
            b = np.einsum("kgi,kgi->kg", tg, eP)
            cols.append((Dt * a[None] + Dp * (b / s2)[None]).sum(axis=2) * w[None])
        J = np.hstack([Ysum, cols[0], cols[1], np.stack(sp, axis=1) if sp else np.zeros((self.neq, 0))])
        return F, J

    def solve(self, v, K, max_nfev=60, tol=1e-14):
        """Levenberg-Marquardt, dual form dx = -J^T (J J^T + lam I)^-1 F (rank-deficient J is fine)."""
        F = self.eval(v, K, False)
        cost = F @ F
        lam = 1e-3
        for it in range(max_nfev):
            if np.abs(F).max() < tol:
                break
            t0 = time.time()
            F, J = self.eval(v, K, True)
            print("  LM it %d: max|F| %.2e cost %.2e lam %.1e (%.0f s)" % (it, np.abs(F).max(), cost, lam, time.time() - t0), flush=True)
            A = J @ J.T
            scale = np.trace(A) / len(A)
            while True:
                try:
                    dx = -J.T @ np.linalg.solve(A + lam * scale * np.eye(len(A)), F)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                v1 = v + dx
                F1 = self.eval(v1, K, False)
                if F1 @ F1 < cost:
                    v, F, cost = v1, F1, F1 @ F1
                    lam = max(lam / 5, 1e-14)
                    break
                lam *= 5
                if lam > 1e8:
                    return v, F
        return v, F

    def nodes(self, v, K):
        w, t, p, ws = self.unpack(v, K)
        X = [self.images(t, p).reshape(-1, 3)]
        W = [np.repeat(w, len(self.G))]
        for s, wsk in zip(self.special, ws):
            X.append(s)
            W.append(np.full(len(s), wsk))
        X, W = np.vstack(X), np.concatenate(W)
        keep = W > 0
        return X[keep], W[keep]


def spread_start(pr, K, iters=300):
    """K orbit representatives spread by minimising the Riesz energy sum |x - y|^-2 of the union of their orbits
    (pairs closer than three times the mean spacing, found with a k-d tree)."""
    from scipy.spatial import cKDTree
    ng = len(pr.G)
    i = np.arange(K) + 0.5
    z = 1 - 2 * i / K
    ph = math.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    v0 = np.stack([r * np.cos(ph), r * np.sin(ph), z], axis=1)
    cutoff = 3.0 * math.sqrt(4 * math.pi / (K * ng))

    def energy(flat):
        v = flat.reshape(K, 3)
        nr = np.linalg.norm(v, axis=1)
        x = v / nr[:, None]
        pts = np.einsum("gij,kj->kgi", pr.G, x).reshape(-1, 3)
        pairs = cKDTree(pts).query_pairs(cutoff, output_type="ndarray")
        d = pts[pairs[:, 0]] - pts[pairs[:, 1]]
        inv = 1.0 / (d ** 2).sum(axis=1)
        e = inv.sum()
        f = (-2.0 * inv ** 2)[:, None] * d
        grad = np.zeros_like(pts)
        np.add.at(grad, pairs[:, 0], f)
        np.add.at(grad, pairs[:, 1], -f)
        gr = np.einsum("gji,kgj->ki", pr.G, grad.reshape(K, ng, 3))      # sum_g g^T grad
        gr = (gr - (gr * x).sum(axis=1)[:, None] * x) / nr[:, None]
        return e, gr.ravel()
    res = minimize(energy, v0.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=iters))
    v = res.x.reshape(K, 3)
    x = v / np.linalg.norm(v, axis=1)[:, None]
    return np.arccos(np.clip(x[:, 2], -1, 1)), np.arctan2(x[:, 1], x[:, 0])


def eliminate(pr, v, K, log=print, tol=2e-13, checkpoint=None, tries=4, batch=8):
    ng = len(pr.G)
    while True:
        w, t, p, ws = pr.unpack(v, K)
        bad_g = [k for k in range(K) if w[k] <= 0]
        bad_s = [i for i in range(len(ws)) if ws[i] <= 0]
        while bad_g or bad_s:
            saved = pr.special
            for drop_g, drop_s in ((bad_g, bad_s), (bad_g[:1], [] if bad_g else bad_s[:1])):
                if len(drop_g) + len(drop_s) == 0:
                    continue
                keep = [k for k in range(K) if k not in drop_g]
                ks = [i for i in range(len(ws)) if i not in drop_s]
                v1 = np.concatenate([w[keep], t[keep], p[keep], ws[ks]])
                pr.special = [saved[i] for i in ks]
                x1, F1 = pr.solve(v1, len(keep), max_nfev=60)
                if np.abs(F1).max() < tol:
                    v, K = x1, len(keep)
                    w, t, p, ws = pr.unpack(v, K)
                    X, W = pr.nodes(v, K)
                    log("removed %d non-positive generic and %d special orbits: %d nodes, residual %.1e" % (len(drop_g), len(drop_s), len(W), np.abs(F1).max()))
                    if checkpoint:
                        np.save(checkpoint, np.concatenate([[K], v]))
                    break
                pr.special = saved
            else:
                raise SystemExit("cannot remove non-positive weights")
            bad_g = [k for k in range(K) if w[k] <= 0]
            bad_s = [i for i in range(len(ws)) if ws[i] <= 0]
        while batch > 1:
            drop = set(np.argsort(w)[:batch].tolist())
            keep = [k for k in range(K) if k not in drop]
            v1 = np.concatenate([w[keep], t[keep], p[keep], ws])
            x1, F1 = pr.solve(v1, K - batch, max_nfev=60)
            w1, _, _, ws1 = pr.unpack(x1, K - batch)
            if np.abs(F1).max() < tol and w1.min() > 0 and (len(ws1) == 0 or ws1.min() > 0):
                v, K = x1, K - batch
                w, t, p, ws = pr.unpack(v, K)
                X, W = pr.nodes(v, K)
                log("removed %d orbits at once: %d nodes, residual %.1e, min weight %.2e" % (batch, len(W), np.abs(F1).max(), W.min()))
                if checkpoint:
                    np.save(checkpoint, np.concatenate([[K], v]))
            else:
                log("  batch of %d failed: residual %.1e, min weight %.2e" % (batch, np.abs(F1).max(), w1.min()))
                batch //= 2
        cand = sorted([(w[k] * ng, "g", k) for k in range(K)] + [(ws[i] * len(pr.special[i]), "s", i) for i in range(len(pr.special))])
        done = False
        for _, kind, idx in cand[:tries]:
            saved = pr.special
            if kind == "g":
                keep = [k for k in range(K) if k != idx]
                v1 = np.concatenate([w[keep], t[keep], p[keep], ws])
                K1 = K - 1
            else:
                v1 = np.concatenate([w, t, p, np.delete(ws, idx)])
                K1 = K
                pr.special = [x for i, x in enumerate(saved) if i != idx]
            x1, F1 = pr.solve(v1, K1, max_nfev=60)
            w1, _, _, ws1 = pr.unpack(x1, K1)
            ok = np.abs(F1).max() < tol and (K1 == 0 or w1.min() > 0) and (kind == "s" or len(ws1) == 0 or ws1.min() > 0)
            if ok and pr.sel is not None:
                ok = np.abs(pr.full_residual(x1, K1)).max() < 1e-12      # the selected rows must imply all equations
            if ok:
                v, K, done = x1, K1, True
                X, W = pr.nodes(v, K)
                log("removed %s %d: %d nodes, residual %.1e, min weight %.2e" % (kind, idx, len(W), np.abs(F1).max(), W.min()))
                if checkpoint:
                    np.save(checkpoint, np.concatenate([[K], v]))
                break
            log("  try %s %d failed: residual %.1e, min generic weight %.2e, special weights %s" % (kind, idx, np.abs(F1).max(), (w1.min() if K1 else 0), np.array2string(ws1, precision=2)))
            pr.special = saved
        if not done:
            return v, K


def write_rule(outdir, degree, X, W, command, group, order):
    from atlas_symmetry import rule_symmetry_key
    from build_atlas import margin, moment_residual
    from rule_io import dumps_rule
    res = moment_residual("sphere", degree, X, W)
    assert res < 1e-11 and W.min() > 0 and margin("sphere", X) > -1e-12, (res, W.min())
    rule = dict(id="CA-S2-%02d-%d-PI-MPC" % (degree, len(W)), family="minimal_pointcount_for_degree_n_PI", domain="sphere", dimension=3,
                degree=degree, points=len(W), quality="PI", symmetry=rule_symmetry_key(dict(domain="sphere", nodes=X, weights=W)), origin="found",
                author="Claude (AI-assisted)",
                method="Rotation group %s on the sphere (surface of the ball): orbits of %d nodes, spherical harmonic moment equations by Levenberg-Marquardt from a Riesz-energy start, then orbits of smallest weight removed one at a time." % (group, order),
                reproduce=dict(script="code/sphere_ico_search.py", seed=None, command=command), nodes=X.tolist(), weights=W.tolist())
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / (rule["id"] + ".json")
    path.write_text(dumps_rule(rule), encoding="utf8", newline="\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--orbits", type=int, required=True, help="generic orbits at the start (about 1.05 x expected)")
    ap.add_argument("--group", choices=["I", "O"], default="I", help="icosahedral (60) or octahedral (24) rotation group")
    ap.add_argument("--energy-iters", type=int, default=300, help="L-BFGS iterations of the Riesz-energy start")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--start-from", type=Path, help="checkpoint of the energy start (K, then v) to skip that phase")
    ap.add_argument("--rule-dir", type=Path)
    a = ap.parse_args()
    log = lambda *x: print(*x, flush=True)
    pr = Problem(a.degree, a.group)
    if a.checkpoint and a.checkpoint.exists():
        arr = np.load(a.checkpoint)
        K, v = int(arr[0]), arr[1:]
        nsp = len(v) - 3 * K
        pr.special = pr.special[len(pr.special) - nsp:] if nsp < 3 else pr.special
        log("resumed: %d orbits" % K)
        if a.degree > 60 and a.group == "O":
            log("invariant equations: %d" % pr.use_invariants())
    else:
        if a.start_from:
            arr = np.load(a.start_from)
            K, v = int(arr[0]), arr[1:]
        else:
            t, p = spread_start(pr, a.orbits, iters=a.energy_iters)
            K = len(t)
            n0 = K * len(pr.G) + sum(len(x) for x in pr.special)
            v = np.concatenate([np.full(K, 4 * math.pi / n0), t, p, np.full(3, 4 * math.pi / n0)])
        if a.degree > 60 and a.group == "O":
            log("invariant equations: %d" % pr.use_invariants())
        elif a.degree > 60:
            rank = pr.select_rows(v, K)
            log("selected %d rows (rank %d)" % (pr.neq, rank))
        if a.checkpoint:
            np.save(a.checkpoint.with_suffix(".start.npy"), np.concatenate([[K], v]))
        v, F = pr.solve(v, K, max_nfev=100)
        for rnd in range(8):
            if pr.sel is None:
                break
            full = pr.full_residual(v, K)
            log("selected rows %d: full residual %.2e" % (pr.neq, np.abs(full).max()))
            if np.abs(full).max() < 1e-13:
                break
            pr.add_rows(full)
            v, F = pr.solve(v, K, max_nfev=100)
        log("special weights %s" % np.array2string(v[3 * K:], precision=3))
        log("start K=%d residual %.2e, min weight %.2e" % (K, np.abs(F).max(), v[:K].min()))
        if np.abs(F).max() > 2e-13:
            sys.exit("start did not converge")
    v, K = eliminate(pr, v, K, log, checkpoint=a.checkpoint)
    if (v[3 * K:] <= 0).any():
        sys.exit("special orbit with non-positive weight remains")
    X, W = pr.nodes(v, K)
    log("final: %d nodes" % len(W))
    if a.rule_dir:
        write_rule(a.rule_dir, a.degree, X, W, " ".join(["python"] + sys.argv), a.group, len(pr.G))


if __name__ == "__main__":
    main()
