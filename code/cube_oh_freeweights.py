#!/usr/bin/env python3
"""Fully symmetric (Oh) positive cube rule with free orbit weights, angle lattice start.

Every orbit is the set of the 48 images of one point (x1, x2, x3) = (cos t1, cos t2, cos t3) under sign changes
and coordinate permutations; coincident images (orbits on symmetry planes) are weighted by their multiplicity, so the
equations never need the orbit type.  An orbit has free angles or angles tied (a, a, b), frozen at 0 or pi/2
(boundary / symmetry planes).  Equations: all products of three even Legendre polynomials Q_i Q_j Q_k, i <= j <= k even,
i + j + k <= degree.  Unknowns: the free angles and log w per orbit.  Levenberg-Marquardt in dual form
step = -J^T (J J^T + lam s I)^-1 r (Cholesky).

Start: folded angle lattice t_k = (k + edge) pi / (m - 1 + 2 edge), orbits k <= l <= n, the orbits with the
smallest rho = prod sin t removed until (unknowns) / (equations) = --excess.

  python code/cube_oh_freeweights.py --degree 25 --excess 1.2 --out runs
"""
import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

PERMS = list(itertools.permutations(range(3)))


class System:
    def __init__(self, d):
        self.d = d
        trip = [(i, j, k) for i in range(0, d + 1, 2) for j in range(i, d + 1, 2) for k in range(j, d + 1, 2) if i + j + k <= d]
        trip.sort(key=lambda t: (sum(t), t))
        self.I = np.array([t[0] for t in trip])
        self.J = np.array([t[1] for t in trip])
        self.Kk = np.array([t[2] for t in trip])
        self.K = len(trip)
        self.target = np.zeros(self.K)
        self.target[0] = 8.0 * math.sqrt(1.0 / 2) ** 3  # Q_0 = sqrt(1/2)
        self.scale = np.sqrt((2 * np.arange(d + 1) + 1) / 2.0)

    def tables(self, c):
        """Q_n(c), dQ_n/dtheta for c = cos(theta) of shape (no, 3); returns arrays (d+1, no, 3)."""
        d = self.d
        P = np.zeros((d + 1,) + c.shape)
        dP = np.zeros_like(P)
        P[0] = 1.0
        if d >= 1:
            P[1] = c
            dP[1] = 1.0
        for n in range(1, d):
            P[n + 1] = ((2 * n + 1) * c * P[n] - n * P[n - 1]) / (n + 1)
            dP[n + 1] = ((2 * n + 1) * (P[n] + c * dP[n]) - n * dP[n - 1]) / (n + 1)
        s = np.sqrt(np.maximum(1.0 - c * c, 0.0))
        sc = self.scale[:, None, None]
        return P * sc, -dP * s[None] * sc

    def eval(self, ang, w, want_jac):
        """Equation values (K,) and per coordinate derivative d value / d theta_q (3, K, no) (times weights)."""
        c = np.cos(ang)
        Q, dQ = self.tables(c)
        no = ang.shape[0]
        val = np.zeros((self.K, no))
        G = np.zeros((3, self.K, no)) if want_jac else None
        for sg in PERMS:
            F = [Q[self.I][:, :, sg[0]], Q[self.J][:, :, sg[1]], Q[self.Kk][:, :, sg[2]]]
            val += F[0] * F[1] * F[2]
            if want_jac:
                D = [dQ[self.I][:, :, sg[0]], dQ[self.J][:, :, sg[1]], dQ[self.Kk][:, :, sg[2]]]
                G[sg[0]] += D[0] * F[1] * F[2]
                G[sg[1]] += F[0] * D[1] * F[2]
                G[sg[2]] += F[0] * F[1] * D[2]
        val *= 8.0
        if want_jac:
            G *= 8.0
        return val, G


class Orbits:
    """ang[o, q] = base[o, q] + p[slot[o, q]] (slot -1: frozen); p = (3 slots per orbit, log w per orbit)."""

    def __init__(self, base, slot):
        self.base = base
        self.slot = slot
        self.no = len(base)

    def angles(self, p):
        th = p[:3 * self.no].reshape(self.no, 3)
        ang = self.base.copy()
        for q in range(3):
            m = self.slot[:, q] >= 0
            ang[m, q] += th[np.where(m)[0], self.slot[m, q]]
        return ang


def residual_jac(sysm, orb, p, want_jac=True):
    no = orb.no
    ang = orb.angles(p)
    w = np.exp(p[3 * no:])
    val, G = sysm.eval(ang, w, want_jac)
    r = (val * w[None]).sum(1) - sysm.target
    if not want_jac:
        return r
    J = np.zeros((sysm.K, 4 * no))
    for q in range(3):
        for s in range(3):
            m = orb.slot[:, q] == s
            if m.any():
                idx = np.where(m)[0]
                J[:, 3 * idx + s] += G[q][:, idx] * w[idx][None]
    J[:, 3 * no:] = val * w[None]
    return r, J


def start(d, K, factor, edge, m_forced=0):
    """Folded lattice orbits with the smallest rho removed down to factor*K unknowns."""
    target = factor * K

    def lattice(m):
        t = (np.arange(m) + edge) * np.pi / (m - 1 + 2 * edge)
        t = t[t <= np.pi / 2 + 1e-9]
        return t

    m = 3
    while True:
        t = lattice(m)
        n = len(t)
        # all orbits: cost 1 (weight) + number of free distinct angles
        if n * (n + 1) * (n + 2) // 6 * 2.5 >= target or m_forced:
            break
        m += 1
    if m_forced:
        t = lattice(m_forced)
    orbs = []
    for a, b, c in itertools.combinations_with_replacement(range(len(t)), 3):
        orbs.append((a, b, c))
    rho = np.array([np.prod(np.sin(t[list(o)])) for o in orbs])

    def make(o):
        a, b, c = o
        ang = [t[a], t[b], t[c]]
        slot = [-1, -1, -1]
        base = [0.0, 0.0, 0.0]
        free = {}
        ns = 0
        for q, (idx, v) in enumerate(zip(o, ang)):
            if v < 1e-9 or abs(v - np.pi / 2) < 1e-9:
                base[q] = v
                continue
            if idx in free:
                slot[q] = free[idx]
            else:
                free[idx] = ns
                slot[q] = ns
                ns += 1
            base[q] = 0.0
        return ang, slot, base, ns

    def cost(keep):
        return sum(1 + make(o)[3] for o, k in zip(orbs, keep) if k)

    keep = np.ones(len(orbs), bool)
    for o in np.argsort(rho):
        keep[o] = False
        if cost(keep) < target:
            keep[o] = True
            break
    base, slot, init, w0 = [], [], [], []
    p_th = []
    for o, k in zip(orbs, keep):
        if not k:
            continue
        ang, sl, bs, ns = make(o)
        th = np.zeros(3)
        for q in range(3):
            if sl[q] >= 0:
                th[sl[q]] = ang[q]
        base.append(bs)
        slot.append(sl)
        p_th.append(th)
        pts = distinct_images(ang)
        w0.append(max(np.prod(np.sin(ang)), 1e-3) * len(pts) / 48.0)
    base = np.array(base)
    slot = np.array(slot, dtype=int)
    w0 = np.array(w0)
    w0 *= 8.0 / (48.0 * w0).sum()
    p = np.concatenate([np.array(p_th).ravel(), np.log(w0)])
    return Orbits(base, slot), p


def start_lattice(kind, m, factor, K, edge):
    """Folded orbits of a centred lattice in angle coordinates: 'bcc' (all indices of equal parity), 'fcc' (even index sum) or 'sc'.

    Angles t_k = (k + edge) pi / (m - 1 + 2 edge), k = 0..m-1 on [0, pi]; folding k -> min(k, m-1-k) gives the Oh orbits.
    With factor > 0 the orbits with the smallest rho = prod sin t are removed until unknowns / equations = factor."""
    t = (np.arange(m) + edge) * np.pi / (m - 1 + 2 * edge)
    seen = set()
    for k in itertools.product(range(m), repeat=3):
        if kind == "bcc" and not (k[0] % 2 == k[1] % 2 == k[2] % 2):
            continue
        if kind == "fcc" and sum(k) % 2:
            continue
        seen.add(tuple(sorted(min(a, m - 1 - a) for a in k)))
    orbs = sorted(seen)
    angs = np.array([[t[a] for a in o] for o in orbs])
    rho = np.prod(np.sin(angs), axis=1)

    def make(o):
        ang = [t[a] for a in o]
        slot, base, free, ns = [-1, -1, -1], [0.0, 0.0, 0.0], {}, 0
        for q, (idx, v) in enumerate(zip(o, ang)):
            if v < 1e-9 or abs(v - np.pi / 2) < 1e-9:
                base[q] = v
            elif idx in free:
                slot[q] = free[idx]
            else:
                free[idx] = ns
                slot[q] = ns
                ns += 1
        return ang, slot, base, ns

    info = [make(o) for o in orbs]
    keep = np.ones(len(orbs), bool)
    cost = int(sum(1 + i[3] for i in info))
    if factor > 0:
        for o in np.argsort(rho):
            c = 1 + info[o][3]
            if cost - c < factor * K:
                break
            keep[o] = False
            cost -= c
    base, slot, th, w0 = [], [], [], []
    for o, kp, (ang, sl, bs, ns) in zip(orbs, keep, info):
        if not kp:
            continue
        v = np.zeros(3)
        for q in range(3):
            if sl[q] >= 0:
                v[sl[q]] = ang[q]
        base.append(bs)
        slot.append(sl)
        th.append(v)
        w0.append(max(np.prod(np.sin(ang)), 1e-3) * len(distinct_images(ang)) / 48.0)
    w0 = np.array(w0)
    w0 *= 8.0 / (48.0 * w0).sum()
    return Orbits(np.array(base), np.array(slot, dtype=int)), np.concatenate([np.array(th).ravel(), np.log(w0)])


def distinct_images(ang):
    x = np.cos(ang)
    S = set()
    for sg in PERMS:
        for sgn in itertools.product((1, -1), repeat=3):
            S.add(tuple(round(float(sgn[q] * x[sg[q]]), 12) + 0.0 for q in range(3)))
    return S


def fix_mass(p, no):
    p = p.copy()
    p[3 * no:] += math.log(8.0 / (48.0 * np.exp(p[3 * no:]).sum()))
    return p


def clip(orb, p):
    no = orb.no
    th = p[:3 * no].reshape(no, 3)
    active = np.zeros((no, 3), bool)
    for q in range(3):
        m = orb.slot[:, q] >= 0
        active[np.where(m)[0], orb.slot[m, q]] = True
    th = np.where(active, np.clip(th, 1e-4, math.pi / 2 - 1e-4), th)
    p = p.copy()
    p[:3 * no] = th.ravel()
    return p


def solve(sysm, orb, p, iters=400, tol=1e-13, ckpt=None, log=True):
    no = orb.no
    p = fix_mass(p, no)
    lam, hist = 1e-3, []
    r = residual_jac(sysm, orb, p, False)
    for k in range(iters):
        m = float(np.abs(r).max())
        if m < tol:
            break
        hist.append(m)
        if len(hist) > 100 and m > 0.9 * hist[-60] and m > 1e-10:
            if log:
                print("stalled", flush=True)
            break
        t0 = time.time()
        r, J = residual_jac(sysm, orb, p)
        M = J @ J.T
        sc = float(np.mean(np.diag(M)))
        ok = False
        for _ in range(25):
            try:
                c = sla.cho_factor(M + lam * sc * np.eye(len(r)), lower=True, check_finite=False)
                y = -sla.cho_solve(c, r, check_finite=False)
            except np.linalg.LinAlgError:
                lam *= 4
                continue
            pn = fix_mass(clip(orb, p + J.T @ y), no)
            rn = residual_jac(sysm, orb, pn, False)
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


def nodes(orb, p):
    no = orb.no
    ang = orb.angles(p)
    w = np.exp(p[3 * no:])
    pts, ws = [], []
    for a, wo in zip(ang, w):
        S = distinct_images(a)
        for q in S:
            pts.append(q)
            ws.append(wo * 48.0 / len(S))
    return np.array(pts), np.array(ws)


def from_rule(path):
    """Orbit structure of a stored Oh rule: ties and frozen coordinates are detected from the nodes."""
    r = json.load(open(path))
    rows = np.array(r["nodes"], dtype=float)
    if "weights" in r:
        X, W = rows[:, :3], np.array(r["weights"], dtype=float)
    else:
        X, W = rows[:, :3], rows[:, 3]
    seen = {}
    for x, w in zip(X, W):
        a = tuple(sorted(np.abs(x), reverse=True))
        seen.setdefault(tuple(round(v, 9) for v in a), (a, w))
    base, slot, th, lw = [], [], [], []
    for a, w in seen.values():
        ang = [math.acos(min(1.0, v)) for v in a]
        sl, bs, t = [-1, -1, -1], [0.0, 0.0, 0.0], np.zeros(3)
        ns, last = 0, None
        for q in range(3):
            if ang[q] < 1e-9 or abs(ang[q] - math.pi / 2) < 1e-9:
                bs[q] = ang[q]
            elif last is not None and abs(ang[q] - ang[last]) < 1e-9:
                sl[q] = sl[last]
            else:
                sl[q] = ns
                t[ns] = ang[q]
                ns += 1
                last = q
        n = len(distinct_images(ang))
        base.append(bs)
        slot.append(sl)
        th.append(t)
        lw.append(math.log(w * n / 48.0))
    return Orbits(np.array(base), np.array(slot, dtype=int)), np.concatenate([np.array(th).ravel(), lw])


def drop(orb, p, keep):
    no = orb.no
    th = p[:3 * no].reshape(no, 3)[keep]
    return Orbits(orb.base[keep], orb.slot[keep]), np.concatenate([th.ravel(), p[3 * no:][keep]])


def eliminate(sysm, orb, p, target, out, degree, tries=6, iters=60):
    """Remove the lightest orbits one by one; accept a removal when the system re-solves quickly."""
    p, r = solve(sysm, orb, p, 100)
    if np.abs(r).max() > 1e-12:
        print("start does not solve", flush=True)
        return
    while True:
        X, W = nodes(orb, p)
        if len(W) <= target:
            break
        no = orb.no
        w = np.exp(p[3 * no:]) * np.array([48.0 / len(distinct_images(a)) for a in orb.angles(p)])
        order = np.argsort(w)
        done = False
        for o in order[:tries]:
            keep = np.ones(no, bool)
            keep[o] = False
            o2, p2 = drop(orb, p, keep)
            p2, r2 = solve(sysm, o2, p2, iters, log=False)
            if np.abs(r2).max() < 1e-12:
                orb, p, done = o2, p2, True
                X, W = nodes(orb, p)
                print("removed orbit -> %d nodes" % len(W), flush=True)
                path = os.path.join(out, "cube_oh_%d_%d.json" % (degree, len(W)))
                json.dump({"degree": degree, "nodes": X.tolist(), "weights": W.tolist()}, open(path, "w"))
                break
        if not done:
            print("no removable orbit among the lightest", tries, flush=True)
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--excess", type=float, default=1.2, help="unknowns / equations of the start")
    ap.add_argument("--edge", type=float, default=0.5, help="distance of the first lattice angle to the boundary in spacings")
    ap.add_argument("--m", type=int, default=0, help="force the lattice size (angles over [0, pi])")
    ap.add_argument("--lat", default="", choices=["", "bcc", "fcc", "sc"], help="centred lattice start with --m rows")
    ap.add_argument("--from-rule", default="")
    ap.add_argument("--target", type=int, default=0)
    ap.add_argument("--tries", type=int, default=6)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    sysm = System(a.degree)
    if a.from_rule:
        orb, p = from_rule(a.from_rule)
        os.makedirs(a.out, exist_ok=True)
        print("rule: orbits", orb.no, "nodes", len(nodes(orb, p)[1]), "equations", sysm.K, flush=True)
        eliminate(sysm, orb, p, a.target, a.out, a.degree, a.tries)
        return
    if a.lat:
        orb, p = start_lattice(a.lat, a.m, a.excess if a.excess > 0 else 0, sysm.K, a.edge)
    else:
        orb, p = start(a.degree, sysm.K, a.excess, a.edge, a.m)
    X, W = nodes(orb, p)
    print("degree", a.degree, "equations", sysm.K, "orbits", orb.no, "unknowns", len(p), "nodes", len(W), flush=True)
    os.makedirs(a.out, exist_ok=True)
    p, r = solve(sysm, orb, p, a.iters, ckpt=os.path.join(a.out, "ckpt_%d.npy" % a.degree))
    res = float(np.abs(r).max())
    X, W = nodes(orb, p)
    print("final residual", res, "nodes", len(W), "min weight", W.min(), flush=True)
    if res < 1e-12:
        path = os.path.join(a.out, "cube_oh_%d_%d.json" % (a.degree, len(W)))
        json.dump({"degree": a.degree, "nodes": X.tolist(), "weights": W.tolist()}, open(path, "w"))
        print("wrote", path)
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
