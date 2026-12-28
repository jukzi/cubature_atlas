#!/usr/bin/env python3
"""Rules with exact theoretical weights for large degrees with full symmetry (family theoretical_weights, tag TW).

Weights are never unknowns: w_i = W rho_i / sum_j rho_j (see code/theoretical_weights.py). Only the orbit angles are unknown, the moment
equations are the symmetry-invariant moments, so the Jacobian stays small:
  square:   D4 orbits (8 nodes, or 4 on the diagonal); even Legendre products P_i(x)P_j(y), i<=j (about d^2/16 equations).
            Start: even angle lattice (i+1/2) pi/m folded to 0<th1<=th2<pi/2, lowest-rho orbits removed; a few extra nodes per failure (environment EXTRA0 = first extra).
  triangle: C3 orbits in sphere angles (lambda = u^2); all orthonormal Dubiner moments (redundant by the symmetry), analytic Jacobian by complex step,
            normal equations accumulated per degree i. Start: nested rings of code/triangle_ring_start.py, N grows by STEP per failure.
  interval: nodes +-cos(theta), N = degree for even and degree - 1 for odd degrees.
Use OMP_NUM_THREADS=3 for the largest square degrees (2 gave a BLAS crash in tests).
Usage: python code/theoretical_weights_sym.py --domain square --degrees 100 --out rules/atlas/asym/theoretical_weights/square
       python code/theoretical_weights_sym.py --domain triangle --degrees 100 --out rules/atlas/asym/theoretical_weights/triangle [--nfactor 1.5 --step 0.01]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import theoretical_weights as tw


def tables(x, d):
    # orthonormal-scaled even Legendre P_k (k=0,2,..,d) and derivative wrt x, via recurrence
    n = len(x)
    P = np.empty((d + 1, n)); D = np.empty((d + 1, n))
    P[0] = 1; D[0] = 0
    if d >= 1: P[1] = x; D[1] = 1
    for k in range(1, d):
        P[k + 1] = ((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1)
        D[k + 1] = ((2 * k + 1) * (P[k] + x * D[k]) - k * D[k - 1]) / (k + 1)
    s = np.sqrt((2 * np.arange(d + 1) + 1) / 2.0)[:, None]
    return (P * s)[::2], (D * s)[::2]

def sq_pairs(d):
    return [(i, j) for i in range(0, d + 1, 2) for j in range(i, d + 1, 2) if i + j <= d and (i, j) != (0, 0)]

class SqSys:
    def __init__(s, d):
        s.d = d; pr = sq_pairs(d)
        s.I = np.array([p[0] // 2 for p in pr]); s.J = np.array([p[1] // 2 for p in pr]); s.K = len(pr)
    def eval_r(s, t1, t2, diag):
        a, b = np.cos(t1), np.cos(t2); rho = np.sin(t1) * np.sin(t2)
        Pa, _ = tables(a, s.d); Pb, _ = tables(b, s.d)
        S = (np.where(diag, 4.0, 8.0) * rho).sum(); out = []
        for c0 in range(0, s.K, 1500):
            I = s.I[c0:c0 + 1500]; J = s.J[c0:c0 + 1500]
            G = 4 * (Pa[I] * Pb[J] + Pa[J] * Pb[I]); G = np.where(diag[None], 4 * Pa[I] * Pa[J], G)
            out.append(4 * (G @ rho) / S)
        return np.concatenate(out)
    def eval(s, t1, t2, diag, jac=True):
        if not jac:
            return s.eval_r(t1, t2, diag)
        # t1,t2: (O,) angles; diag: bool array (O,) (then t2 == t1)
        a, b = np.cos(t1), np.cos(t2)
        Pa, Da = tables(a, s.d); Pb, Db = tables(b, s.d)
        I, J = s.I, s.J
        c = np.where(diag, 1.0, 1.0)
        mult = np.where(diag, 4.0, 8.0)  # sq_nodes per orbit
        rho = np.sin(t1) * np.sin(t2)
        # sum over orbit of P_i(x)P_j(y): generic 4(PiaPjb+PjaPib), diag 4 PiaPja
        G = 4 * (Pa[I] * Pb[J] + Pa[J] * Pb[I])
        G = np.where(diag[None], 4 * Pa[I] * Pa[J], G)
        S = (mult * rho).sum()
        A = G @ rho
        r = 4 * A / S
        if not jac: return r
        # derivatives wrt th1, th2 (generic); diag: single param t, both move
        dG1 = 4 * (Da[I] * (-np.sin(t1)) * Pb[J] + Da[J] * (-np.sin(t1)) * Pb[I])
        dG2 = 4 * (Pa[I] * Db[J] * (-np.sin(t2)) + Pa[J] * Db[I] * (-np.sin(t2)))
        dGd = 4 * (Da[I] * Pa[J] + Pa[I] * Da[J]) * (-np.sin(t1))
        drho1 = np.cos(t1) * np.sin(t2); drho2 = np.sin(t1) * np.cos(t2)
        dS1 = mult * drho1; dS2 = mult * drho2
        J1 = 4 * ((dG1 * rho + G * drho1) / S - np.outer(A, dS1) / S ** 2)
        J2 = 4 * ((dG2 * rho + G * drho2) / S - np.outer(A, dS2) / S ** 2)
        # diag: param t moves both
        drhod = 2 * np.sin(t1) * np.cos(t1)
        Jd = 4 * ((dGd * rho + G * drhod) / S - np.outer(A, mult * drhod) / S ** 2)
        gi = np.where(~diag)[0]; di = np.where(diag)[0]
        Jfull = np.concatenate([J1[:, gi], J2[:, gi], Jd[:, di]], 1)
        return r, Jfull

def sq_unpack(p, ng, nd):
    t1 = np.concatenate([p[:ng], p[2 * ng:]]); t2 = np.concatenate([p[ng:2 * ng], p[2 * ng:]])
    diag = np.concatenate([np.zeros(ng, bool), np.ones(nd, bool)])
    return t1, t2, diag

def sq_lm(sysm, p, ng, nd, it=200, tol=1e-13, log=False):
    t1, t2, dg = sq_unpack(p, ng, nd); r, J = sysm.eval(t1, t2, dg); lam = 1e-2
    for k in range(it):
        m = np.abs(r).max()
        if log: print(k, m, lam, flush=True)
        if m < tol: break
        A = J.T @ J; g = J.T @ r; ok = False
        dA = np.diag(A) + 1e-14
        for _ in range(30):
            try: st = np.linalg.solve(A + lam * np.diag(dA), -g)
            except np.linalg.LinAlgError: lam *= 4; continue
            pn = np.clip(p + st, 1e-4, np.pi / 2 - 1e-4)
            if nd == 0 or ng == 0 or True:
                pass
            t1n, t2n, dgn = sq_unpack(pn, ng, nd)
            rn = sysm.eval(t1n, t2n, dgn, jac=False)
            if rn @ rn < r @ r:
                p = pn; r, J = sysm.eval(t1n, t2n, dgn); lam = max(lam / 4, 1e-14); ok = True; break
            lam *= 4
        if not ok: break
    return p, r


def sq_normal(sysm, p, ng, nd, chunk=1500):
    t1, t2, diag = sq_unpack(p, ng, nd)
    a, b = np.cos(t1), np.cos(t2)
    Pa, Da = tables(a, sysm.d); Pb, Db = tables(b, sysm.d)
    mult = np.where(diag, 4.0, 8.0); rho = np.sin(t1) * np.sin(t2)
    S = (mult * rho).sum()
    drho1 = np.cos(t1) * np.sin(t2); drho2 = np.sin(t1) * np.cos(t2)
    drhod = 2 * np.sin(t1) * np.cos(t1)
    dS1 = mult * drho1; dS2 = mult * drho2
    gi = np.where(~diag)[0]; di = np.where(diag)[0]
    n = 2 * len(gi) + len(di)
    A_ = np.zeros((n, n)); g_ = np.zeros(n); rs = []
    for c0 in range(0, sysm.K, chunk):
        I = sysm.I[c0:c0 + chunk]; J = sysm.J[c0:c0 + chunk]
        G = 4 * (Pa[I] * Pb[J] + Pa[J] * Pb[I]); G = np.where(diag[None], 4 * Pa[I] * Pa[J], G)
        Am = G @ rho; r = 4 * Am / S
        dG1 = 4 * (Da[I] * (-np.sin(t1)) * Pb[J] + Da[J] * (-np.sin(t1)) * Pb[I])
        dG2 = 4 * (Pa[I] * Db[J] * (-np.sin(t2)) + Pa[J] * Db[I] * (-np.sin(t2)))
        dGd = 4 * (Da[I] * Pa[J] + Pa[I] * Da[J]) * (-np.sin(t1))
        J1 = 4 * ((dG1 * rho + G * drho1) / S - np.outer(Am, dS1) / S ** 2)
        J2 = 4 * ((dG2 * rho + G * drho2) / S - np.outer(Am, dS2) / S ** 2)
        Jd = 4 * ((dGd * rho + G * drhod) / S - np.outer(Am, mult * drhod) / S ** 2)
        Jc = np.concatenate([J1[:, gi], J2[:, gi], Jd[:, di]], 1)
        A_ += Jc.T @ Jc; g_ += Jc.T @ r; rs.append(r)
    return np.concatenate(rs), A_, g_

def sq_lm2(sysm, p, ng, nd, it=200, tol=1e-13, log=False):
    r, A, g = sq_normal(sysm, p, ng, nd); lam = 1e-2
    for k in range(it):
        m = np.abs(r).max()
        if log: print(k, m, lam, flush=True)
        if m < tol: break
        ok = False; dA = np.diag(A) + 1e-14
        for _ in range(30):
            try: st = np.linalg.solve(A + lam * np.diag(dA), -g)
            except np.linalg.LinAlgError: lam *= 4; continue
            pn = np.clip(p + st, 1e-4, np.pi / 2 - 1e-4)
            rn = sysm.eval(*sq_unpack(pn, ng, nd), jac=False)
            if rn @ rn < r @ r:
                p = pn; r, A, g = sq_normal(sysm, p, ng, nd); lam = max(lam / 4, 1e-14); ok = True; break
            lam *= 4
        if not ok: break
    return p, r

def sq_start(d, K, nextra):
    # even lattice, folded orbits (k<=l), drop lowest-rho orbits until 2g+h >= K+nextra
    m = 2
    while True:
        h = m // 2; g = h * (h - 1) // 2
        if 2 * g + h >= K + nextra: break
        m += 2
    t = (np.arange(m // 2) + .5) * np.pi / m
    orb = [(t[k], t[l]) for k in range(len(t)) for l in range(k, len(t))]
    rho = np.array([np.sin(a) * np.sin(b) for a, b in orb])
    isd = np.array([k == l for k in range(len(t)) for l in range(k, len(t))])
    order = np.argsort(rho)
    keep = np.ones(len(orb), bool)
    cnt = lambda kp: 2 * (kp & ~isd).sum() + (kp & isd).sum()
    for o in order:
        keep[o] = False
        if cnt(keep) < K + nextra: keep[o] = True; break
    # note: removal leaves cnt >= K+nextra
    ks = [i for i in range(len(orb)) if keep[i]]
    gen = [orb[i] for i in ks if not isd[i]]; dia = [orb[i] for i in ks if isd[i]]
    p = np.concatenate([[a for a, b in gen], [b for a, b in gen], [a for a, b in dia]])
    return p, len(gen), len(dia)

def sq_nodes(p, ng, nd):
    t1, t2, dg = sq_unpack(p, ng, nd); pts = []
    for a, b, dd in zip(t1, t2, dg):
        x, y = np.cos(a), np.cos(b)
        S = {(sx * x, sy * y) for sx in (1, -1) for sy in (1, -1)}
        S |= {(sx * y, sy * x) for sx in (1, -1) for sy in (1, -1)}
        pts += list(S) if not dd else [(sx * x, sy * x) for sx in (1, -1) for sy in (1, -1)]
    return np.array(pts)

def sq_run(d, step=None, maxextra=None, log=True):
    sysm = SqSys(d); K = sysm.K
    step = step or max(1, K // 100)
    for extra in range(int(__import__("os").environ.get("EXTRA0","0")), (maxextra or K), step):
        p, ng, nd = sq_start(d, K, extra)
        p, r = sq_lm2(sysm, p, ng, nd, log=(d>=200))
        if log: print(d, "K", K, "extra", extra, "g", ng, "h", nd, "N", 8 * ng + 4 * nd, "res", np.abs(r).max(), flush=True)
        if np.abs(r).max() < 1e-13:
            X = sq_nodes(p, ng, nd)
            th = np.arccos(X)
            rho = np.prod(np.sin(th), 1); w = 4 * rho / rho.sum()
            D = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(len(X)) if len(X) < 4000 else None
            if D is None or D.min() > 1e-5: return X, w
    return None


def dubiner_rows(lam, d, cb):
    """Yield (rows (nj,N) complex/real) of orthonormal Dubiner phi_ij at tri_nodes lam (N,3), per i, for all i+j<=d, excluding (0,0)."""
    l1 = lam[:, 0]; s = 1 - l1
    xi = (lam[:, 1] - lam[:, 2]) / s
    t = 1 - 2 * s
    # Legendre P_i(xi) by recurrence, running
    Pm = np.ones_like(xi); P = xi.copy() if d >= 1 else None
    spow = np.ones_like(xi)
    for i in range(d + 1):
        Pi = Pm if i == 0 else (P if i == 1 else None)
        if i >= 2:
            Pn = ((2 * i - 1) * xi * P - (i - 1) * Pm) / i; Pm, P = P, Pn; Pi = P
        elif i == 0: Pi = np.ones_like(xi)
        else: Pi = xi
        base = Pi * spow
        a = 2 * i + 1; nj = d - i + 1
        J = np.empty((nj,) + base.shape, dtype=base.dtype)
        J[0] = 1
        if nj > 1: J[1] = (a + 1) + (a + 2) * (t - 1) / 2
        for n in range(1, nj - 1):
            A = 2 * (n + 1) * (n + a + 1) * (2 * n + a)
            B = (2 * n + a + 1) * ((2 * n + a + 2) * (2 * n + a) * t + a * a)
            C = 2 * (n + a) * n * (2 * n + a + 2)
            J[n + 1] = (B * J[n] - C * J[n - 1]) / A
        c = np.sqrt((2 * i + 1) * (i + np.arange(nj) + 1.0))[:, None]
        R = J * base[None] * c
        if i == 0: R = R[1:]
        yield R
        spow = spow * s

def tri_build(par, cent):
    a, b = par[:, 0], par[:, 1]
    u = np.stack([np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)], 1)
    lam = u * u
    return np.stack([np.roll(lam, k, axis=1) for k in range(3)], 1)  # (O,3,3)

def tri_system(p, d, cent, jac=True):
    O = len(p) // 2; par = p.reshape(2, O).T
    lam = tri_build(par, cent).reshape(-1, 3)
    if cent: lam = np.vstack([lam, [[1 / 3] * 3]])
    N = len(lam)
    rho = np.sqrt(lam.prod(1)); S = rho.sum()
    out_r = []
    JtJ = None
    h = 1e-30
    rows_r = []
    if jac:
        pa = par.copy().astype(complex); pa[:, 0] += 1j * h
        pb = par.copy().astype(complex); pb[:, 1] += 1j * h
        def mk(pc):
            l = tri_build(pc, cent).reshape(-1, 3)
            if cent: l = np.vstack([l, np.array([[1 / 3] * 3], dtype=complex)])
            return l
        la, lb = mk(pa), mk(pb)
        ra = np.sqrt(la.prod(1)); rb = np.sqrt(lb.prod(1))
        dra = ra.imag / h; drb = rb.imag / h
        gens = [dubiner_rows(lam, d, cent), dubiner_rows(la, d, cent), dubiner_rows(lb, d, cent)]
        n3 = 3 * O
        dSa = dra[:n3].reshape(O, 3).sum(1); dSb = drb[:n3].reshape(O, 3).sum(1)
        nunk = 2 * O
        JtJ = np.zeros((nunk, nunk)); Jtr = np.zeros(nunk)
        rr = []
        for R0, Ra, Rb in zip(*gens):
            r = (R0 @ rho) / S
            Ga = Ra.imag / h; Gb = Rb.imag / h
            Fa = (Ga * rho[None] + R0 * dra[None])[:, :n3].reshape(len(r), O, 3).sum(2)
            Fb = (Gb * rho[None] + R0 * drb[None])[:, :n3].reshape(len(r), O, 3).sum(2)
            Ja = (Fa - np.outer(r, dSa)) / S; Jb = (Fb - np.outer(r, dSb)) / S
            Jc = np.concatenate([Ja, Jb], 1)
            JtJ += Jc.T @ Jc; Jtr += Jc.T @ r; rr.append(r)
        r = np.concatenate(rr)
        return r, JtJ, Jtr
    r = np.concatenate([(R0 @ rho) / S for R0 in dubiner_rows(lam, d, cent)])
    return r

def tri_lm(p, d, cent, it=100, tol=1e-13, log=True):
    r, A, g = tri_system(p, d, cent); lam = 1e-2; t0 = time.time()
    for k in range(it):
        m = np.abs(r).max()
        if log: print(k, "res", m, "lam", lam, "t", int(time.time() - t0), flush=True)
        if m < tol: break
        ok = False; dA = np.diag(A) + 1e-14
        for _ in range(30):
            try: st = np.linalg.solve(A + lam * np.diag(dA), -g)
            except np.linalg.LinAlgError: lam *= 4; continue
            pn = p + st
            rn = tri_system(pn, d, cent, jac=False)
            if rn @ rn < r @ r:
                p = pn; r, A, g = tri_system(p, d, cent); lam = max(lam / 4, 1e-14); ok = True; break
            lam *= 4
        if not ok: break
    return p, r

def tri_nodes(p, cent):
    par = p.reshape(2, -1).T; lam = tri_build(par, cent).reshape(-1, 3)
    if cent: lam = np.vstack([lam, [[1 / 3] * 3]])
    return lam

def tri_start(d, ntarget):
    import cubature_generic as cg, triangle_ring_start as trs
    de = 1
    while cg.counting_value("simplex", 2, de) < ntarget: de += 1
    z = cg.counting_value("simplex", 2, de)
    _, n, cent, _, _, reps = trs.build_start(de, extra=ntarget - z)
    a = np.arccos(np.clip(reps[:, 0], -1, 1)); b = np.arctan2(reps[:, 2], reps[:, 1])
    return cent, np.concatenate([a, b])

def iv_run(d):
    n = d if d % 2 == 0 else d - 1
    while True:
        m = n // 2; odd = n % 2
        th = (np.arange(m) + .5 + (0 if not odd else 0.5)) * np.pi / (n) if False else (np.arange(m) + .5) * np.pi / n
        # nodes cos(th) >0 , mirrored; odd n adds centre
        K = d // 2
        def res(th, jac):
            x = np.cos(th); P, D = tables(x, d)  # even k rows 0,2,..
            rho = np.sin(th); mult = 2.0; S = mult * rho.sum() + (1.0 if odd else 0.0)
            Pc = tables(np.array([0.0]), d)[0][:, 0] if odd else 0
            A = 2 * (P[1:] @ rho) + (Pc[1:] if odd else 0)
            r = 2 * A / S
            if not jac: return r
            dA = 2 * (D[1:] * (-np.sin(th)) * rho + P[1:] * np.cos(th))
            dS = 2 * np.cos(th)
            J = 2 * (dA / S - np.outer(A, dS) / S ** 2)
            return r, J
        lam = 1e-2; r, J = res(th, True)
        for it in range(300):
            if np.abs(r).max() < 1e-14: break
            A = J.T @ J; g = J.T @ r; ok = False
            for _ in range(30):
                st = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-14), -g)
                tn = np.clip(th + st, 1e-6, np.pi / 2 - 1e-6) if True else th + st
                rn = res(tn, False)
                if rn @ rn < r @ r: th = tn; r, J = res(th, True); lam = max(lam / 4, 1e-14); ok = True; break
                lam *= 4
            if not ok: break
        print(d, n, np.abs(r).max(), flush=True)
        if np.abs(r).max() < 1e-13 and len(set(np.round(th, 9))) == m:
            x = np.concatenate([np.cos(th), -np.cos(th), [0.0] if odd else []]); rho = np.sqrt(1 - x * x)
            return np.sort(x), 2 * rho[np.argsort(x)] / rho.sum()
        n += 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["square", "triangle", "interval"], required=True)
    ap.add_argument("--degrees", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nfactor", type=float, default=1.5)
    ap.add_argument("--step", type=float, default=0.01)
    a = ap.parse_args()
    for d in tw.parse_range(a.degrees):
        cmd = "python code/theoretical_weights_sym.py --domain %s --degrees %d --out %s" % (a.domain, d, a.out)
        if a.domain == "square":
            r = sq_run(d)
            if r is None:
                print("no rule", d); continue
            X, w = r
            m = ("Weights w_i = 4 rho_i / sum_j rho_j, rho = sqrt((1-x^2)(1-y^2)) (not unknowns), only the nodes solved with Levenberg-Marquardt in the angles x = cos theta with full D4 symmetry (orbit angles are the unknowns); "
                 "start: even angle lattice (i+1/2) pi/m folded to the fundamental domain with the lowest-rho orbits removed")
            print(tw.write_rule(a.out, "square", d, X, w, m, cmd))
        elif a.domain == "triangle":
            import cubature_generic as cg
            z = cg.counting_value("simplex", 2, d)
            nt = int(z * a.nfactor)
            while True:
                cent, p0 = tri_start(d, nt)
                p, r = tri_lm(p0, d, cent, log=False)
                X = tri_nodes(p, cent)
                print("d", d, "N", len(X), "res", np.abs(r).max(), flush=True)
                if np.abs(r).max() < 1e-13:
                    D = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(len(X)) if len(X) < 6000 else None
                    if D is None or D.min() > 1e-4:
                        rho = np.sqrt(X.prod(1)); w = 0.5 * rho / rho.sum()
                        m = ("C3 symmetric, weights w_i = (1/2) sqrt(l1 l2 l3)_i / sum_j sqrt(l1 l2 l3)_j (not unknowns), only the orbit angles solved with Levenberg-Marquardt in the sphere angles (lambda = u^2), "
                             "analytic Jacobian on the orthonormal Dubiner moments; start: nested rings of code/triangle_ring_start.py scaled to N nodes")
                        print(tw.write_rule(a.out, "triangle", d, X[:, 1:], w, m, cmd))
                        break
                nt = int(nt * (1 + a.step)) + 1
        else:
            x, w = iv_run(d)
            n = len(x)
            deg = d + 1 if n == d else d
            m = tw.__dict__.get("INTERVAL_METHOD") or "Symmetric nodes, weights w_i = 2 sqrt(1-x_i^2) / sum_j sqrt(1-x_j^2) (not unknowns), only the nodes solved with Levenberg-Marquardt in the angle theta = arccos x from equal-angle starts"
            print(tw.write_rule(a.out, "interval", deg, np.asarray(x).reshape(-1, 1), w, m, cmd))


if __name__ == "__main__":
    main()
