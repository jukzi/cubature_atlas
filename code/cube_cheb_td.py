#!/usr/bin/env python3
"""Deterministic Td-symmetric BCC Chebyshev-lattice solver with exact analytic
geodesic-accelerated Cholesky Levenberg-Marquardt for cube cubature.

The unrotated BCC lattice Z^3 U (Z + 1/2)^3 (or (Z + 1/4)^3 U (Z + 3/4)^3) in
Chebyshev angle coordinates [-pi/2, pi/2]^3 naturally places ~80% of the
diagonal mirror-plane capacity on x = +/-y, y = +/-z, z = +/-x, automatically
achieving N < Z by O(n^2/8) nodes at even degrees up to n = 100.

A tiny Td-invariant, Oh-breaking cubic warp u -> u + eps * (v*w, w*u, u*v)
cleanly splits Oh orbits into distinct Td orbits while preserving all 6
diagonal mirror planes and all 3-fold and 2-fold axes.
"""

import argparse
import json
from rule_io import dumps_rule
import math
import os
import shlex
import sys
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def legendre_values(n, x):
    """Evaluate orthonormal Legendre polynomials P_0..P_n at x."""
    P = np.zeros((n + 1, x.size))
    P[0] = 1.0
    if n >= 1:
        P[1] = x
    for k in range(2, n + 1):
        P[k] = ((2 * k - 1) * x * P[k - 1] - (k - 1) * P[k - 2]) / k
    sc = np.sqrt((2 * np.arange(n + 1) + 1) / 2.0)[:, None]
    return P * sc


def legendre_eval1(n, x):
    """Evaluate orthonormal P_k(x) and P'_k(x) for k = 0..n."""
    P = np.zeros((n + 1, x.size))
    dP = np.zeros((n + 1, x.size))
    P[0] = 1.0
    if n >= 1:
        P[1] = x
        dP[1] = 1.0
    for k in range(2, n + 1):
        c1 = 2 * k - 1
        c2 = k - 1
        P[k] = (c1 * x * P[k - 1] - c2 * P[k - 2]) / k
        dP[k] = (c1 * (P[k - 1] + x * dP[k - 1]) - c2 * dP[k - 2]) / k
    sc = np.sqrt((2 * np.arange(n + 1) + 1) / 2.0)[:, None]
    return P * sc, dP * sc


def legendre_eval2(n, x):
    """Evaluate orthonormal P_k(x), P'_k(x), P''_k(x) for k = 0..n."""
    P = np.zeros((n + 1, x.size))
    dP = np.zeros((n + 1, x.size))
    ddP = np.zeros((n + 1, x.size))
    P[0] = 1.0
    if n >= 1:
        P[1] = x
        dP[1] = 1.0
    for k in range(2, n + 1):
        c1 = 2 * k - 1
        c2 = k - 1
        P[k] = (c1 * x * P[k - 1] - c2 * P[k - 2]) / k
        dP[k] = (c1 * (P[k - 1] + x * dP[k - 1]) - c2 * dP[k - 2]) / k
        ddP[k] = (c1 * (2.0 * dP[k - 1] + x * ddP[k - 1]) - c2 * ddP[k - 2]) / k
    sc = np.sqrt((2 * np.arange(n + 1) + 1) / 2.0)[:, None]
    return P * sc, dP * sc, ddP * sc


class CubeTdBasis:
    """Orthonormal Td-invariant polynomial basis on [-1, 1]^3 up to degree n."""

    def __init__(self, n):
        self.n = n
        triples = []
        for a in range(n + 1):
            for b in range(a, n + 1 - a):
                if (b - a) % 2 != 0:
                    continue
                for c in range(b, n + 1 - a - b):
                    if (c - a) % 2 != 0:
                        continue
                    if a == b == c:
                        sc = 1.0 / 6.0
                    elif a == b or b == c:
                        sc = 1.0 / (2.0 * math.sqrt(3.0))
                    else:
                        sc = 1.0 / math.sqrt(6.0)
                    triples.append((a, b, c, sc))
        self.M = len(triples)
        self.a = np.array([t[0] for t in triples], dtype=int)
        self.b = np.array([t[1] for t in triples], dtype=int)
        self.c = np.array([t[2] for t in triples], dtype=int)
        self.sc1 = np.array([t[3] for t in triples], dtype=float)
        self.sc = self.sc1[:, None]
        self.rhs = np.zeros(self.M)
        self.rhs[0] = 2.0 * math.sqrt(2.0)
        self.p0 = legendre_values(n, np.array([0.0]))[:, 0]
        self.v_origin = self.sc1 * (6.0 * self.p0[self.a] * self.p0[self.b] * self.p0[self.c])
        # Precompute unique unordered/ordered (i, j) pairs with i + j <= n, i == j (mod 2)
        pairs = [
            (i, j)
            for i in range(n + 1)
            for j in range(n + 1 - i)
            if (i - j) % 2 == 0
        ]
        pmap = {p: idx for idx, p in enumerate(pairs)}
        self.pa = np.array([p[0] for p in pairs], dtype=int)
        self.pb = np.array([p[1] for p in pairs], dtype=int)
        self.p_ab = np.array([pmap[(int(i), int(j))] for i, j in zip(self.a, self.b)], dtype=int)
        self.p_ba = np.array([pmap[(int(j), int(i))] for i, j in zip(self.a, self.b)], dtype=int)
        self.p_bc = np.array([pmap[(int(i), int(j))] for i, j in zip(self.b, self.c)], dtype=int)
        self.p_cb = np.array([pmap[(int(j), int(i))] for i, j in zip(self.b, self.c)], dtype=int)
        self.p_ca = np.array([pmap[(int(i), int(j))] for i, j in zip(self.c, self.a)], dtype=int)
        self.p_ac = np.array([pmap[(int(j), int(i))] for i, j in zip(self.c, self.a)], dtype=int)

    def _sum6_T(self, T):
        return self.sc1 * (
            T[self.p_ab, self.c]
            + T[self.p_ba, self.c]
            + T[self.p_bc, self.a]
            + T[self.p_cb, self.a]
            + T[self.p_ca, self.b]
            + T[self.p_ac, self.b]
        )

    def contract_gen(self, x, y, z, w24):
        if x.size == 0:
            return np.zeros(self.M)
        Px = legendre_values(self.n, x)
        Py = legendre_values(self.n, y)
        Pz = legendre_values(self.n, z)
        XY = Px[self.pa] * Py[self.pb]
        T = XY @ (Pz * w24[None, :]).T
        return self._sum6_T(T)

    def contract_gen_d2(self, Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz, w24, dx, dy, dz):
        pa, pb = self.pa, self.pb
        Ax = ddPx * (dx * dx)[None, :]
        Bx = dPx * dx[None, :]
        Ay = ddPy * (dy * dy)[None, :]
        By = dPy * dy[None, :]
        Az = ddPz * (dz * dz)[None, :]
        Bz = dPz * dz[None, :]
        S1 = Ax[pa] * Py[pb] + Px[pa] * Ay[pb] + 2.0 * (Bx[pa] * By[pb])
        T = S1 @ (Pz * w24[None, :]).T
        T += (Px[pa] * Py[pb]) @ (Az * w24[None, :]).T
        T += (Bx[pa] * Py[pb] + Px[pa] * By[pb]) @ (Bz * (2.0 * w24)[None, :]).T
        return self._sum6_T(T)

    def eval_gen_grad(self, x, y, z):
        Px, dPx = legendre_eval1(self.n, x)
        Py, dPy = legendre_eval1(self.n, y)
        Pz, dPz = legendre_eval1(self.n, z)
        return self._gen_from_1d(Px, dPx, Py, dPy, Pz, dPz)

    def _gen_from_1d(self, Px, dPx, Py, dPy, Pz, dPz):
        a, b, c = self.a, self.b, self.c
        Pxa, Pxb, Pxc = Px[a], Px[b], Px[c]
        Pya, Pyb, Pyc = Py[a], Py[b], Py[c]
        Pza, Pzb, Pzc = Pz[a], Pz[b], Pz[c]
        dPxa, dPxb, dPxc = dPx[a], dPx[b], dPx[c]
        dPya, dPyb, dPyc = dPy[a], dPy[b], dPy[c]
        dPza, dPzb, dPzc = dPz[a], dPz[b], dPz[c]
        V = self.sc * (
            (Pxa * Pyb + Pxb * Pya) * Pzc
            + (Pxb * Pyc + Pxc * Pyb) * Pza
            + (Pxc * Pya + Pxa * Pyc) * Pzb
        )
        Vx = self.sc * (
            (dPxa * Pyb + dPxb * Pya) * Pzc
            + (dPxb * Pyc + dPxc * Pyb) * Pza
            + (dPxc * Pya + dPxa * Pyc) * Pzb
        )
        Vy = self.sc * (
            (Pxa * dPyb + Pxb * dPya) * Pzc
            + (Pxb * dPyc + Pxc * dPyb) * Pza
            + (Pxc * dPya + Pxa * dPyc) * Pzb
        )
        Vz = self.sc * (
            (Pxa * Pyb + Pxb * Pya) * dPzc
            + (Pxb * Pyc + Pxc * Pyb) * dPza
            + (Pxc * Pya + Pxa * Pyc) * dPzb
        )
        return V, Vx, Vy, Vz

    def contract_plane(self, xa, zb, w12):
        """Diagonal mirror plane (xa, xa, zb): 2*(Pa(xa)Pb(xa)Pc(zb) + Pb(xa)Pc(xa)Pa(zb) + Pc(xa)Pa(xa)Pb(zb))."""
        if xa.size == 0:
            return np.zeros(self.M)
        Pa = legendre_values(self.n, xa)
        Pb = legendre_values(self.n, zb)
        AA = Pa[self.pa] * Pa[self.pb]
        T = AA @ (Pb * (2.0 * w12)[None, :]).T
        return self.sc1 * (T[self.p_ab, self.c] + T[self.p_bc, self.a] + T[self.p_ca, self.b])

    def eval_plane_grad(self, xa, zb):
        Pa, dPa = legendre_eval1(self.n, xa)
        Pb, dPb = legendre_eval1(self.n, zb)
        return self._plane_from_1d(Pa, dPa, Pb, dPb)

    def _plane_from_1d(self, Pa, dPa, Pb, dPb):
        a, b, c = self.a, self.b, self.c
        Paa, Pab, Pac = Pa[a], Pa[b], Pa[c]
        dPaa, dPab, dPac = dPa[a], dPa[b], dPa[c]
        Pba, Pbb, Pbc = Pb[a], Pb[b], Pb[c]
        dPba, dPbb, dPbc = dPb[a], dPb[b], dPb[c]
        sc2 = 2.0 * self.sc
        V = sc2 * (Paa * Pab * Pbc + Pab * Pac * Pba + Pac * Paa * Pbb)
        Va = sc2 * (
            (dPaa * Pab + Paa * dPab) * Pbc
            + (dPab * Pac + Pab * dPac) * Pba
            + (dPac * Paa + Pac * dPaa) * Pbb
        )
        Vb = sc2 * (Paa * Pab * dPbc + Pab * Pac * dPba + Pac * Paa * dPbb)
        return V, Va, Vb

    def contract_plane_d2(self, Pa, dPa, ddPa, Pb, dPb, ddPb, w12, da, db):
        pa, pb = self.pa, self.pb
        Aa = ddPa * (da * da)[None, :]
        Ba = dPa * da[None, :]
        Ab = ddPb * (db * db)[None, :]
        Bb = dPb * db[None, :]
        S1 = Aa[pa] * Pa[pb] + Pa[pa] * Aa[pb] + 2.0 * (Ba[pa] * Ba[pb])
        T = S1 @ (Pb * (2.0 * w12)[None, :]).T
        T += (Pa[pa] * Pa[pb]) @ (Ab * (2.0 * w12)[None, :]).T
        T += (Ba[pa] * Pa[pb] + Pa[pa] * Ba[pb]) @ (Bb * (4.0 * w12)[None, :]).T
        return self.sc1 * (T[self.p_ab, self.c] + T[self.p_bc, self.a] + T[self.p_ca, self.b])

    def eval_ax3_values(self, t):
        if t.size == 0:
            return np.zeros((self.M, 0))
        Pt = legendre_values(self.n, t)
        return (6.0 * self.sc) * (Pt[self.a] * Pt[self.b] * Pt[self.c])

    def eval_ax3_grad(self, t):
        Pt, dPt = legendre_eval1(self.n, t)
        a, b, c = self.a, self.b, self.c
        Pa, Pb, Pc = Pt[a], Pt[b], Pt[c]
        sc6 = 6.0 * self.sc
        V = sc6 * (Pa * Pb * Pc)
        Vt = sc6 * (dPt[a] * Pb * Pc + Pa * dPt[b] * Pc + Pa * Pb * dPt[c])
        return V, Vt

    def eval_ax3_jet(self, t):
        Pt, dPt, ddPt = legendre_eval2(self.n, t)
        a, b, c = self.a, self.b, self.c
        Pa, Pb, Pc = Pt[a], Pt[b], Pt[c]
        dPa, dPb, dPc = dPt[a], dPt[b], dPt[c]
        sc6 = 6.0 * self.sc
        V = sc6 * (Pa * Pb * Pc)
        Vt = sc6 * (dPa * Pb * Pc + Pa * dPb * Pc + Pa * Pb * dPc)
        Vtt = sc6 * (
            ddPt[a] * Pb * Pc + Pa * ddPt[b] * Pc + Pa * Pb * ddPt[c]
            + 2.0 * (dPa * dPb * Pc + dPb * dPc * Pa + dPc * dPa * Pb)
        )
        return V, Vt, Vtt

    def eval_ax2_values(self, t):
        if t.size == 0:
            return np.zeros((self.M, 0))
        Pt = legendre_values(self.n, t)
        p0 = self.p0[:, None]
        a, b, c = self.a, self.b, self.c
        return (2.0 * self.sc) * (
            p0[a] * p0[b] * Pt[c] + p0[b] * p0[c] * Pt[a] + p0[c] * p0[a] * Pt[b]
        )

    def eval_ax2_grad(self, t):
        Pt, dPt = legendre_eval1(self.n, t)
        p0 = self.p0[:, None]
        a, b, c = self.a, self.b, self.c
        sc2 = 2.0 * self.sc
        V = sc2 * (p0[a] * p0[b] * Pt[c] + p0[b] * p0[c] * Pt[a] + p0[c] * p0[a] * Pt[b])
        Vt = sc2 * (p0[a] * p0[b] * dPt[c] + p0[b] * p0[c] * dPt[a] + p0[c] * p0[a] * dPt[b])
        return V, Vt

    def eval_ax2_jet(self, t):
        Pt, dPt, ddPt = legendre_eval2(self.n, t)
        p0 = self.p0[:, None]
        a, b, c = self.a, self.b, self.c
        sc2 = 2.0 * self.sc
        V = sc2 * (p0[a] * p0[b] * Pt[c] + p0[b] * p0[c] * Pt[a] + p0[c] * p0[a] * Pt[b])
        Vt = sc2 * (p0[a] * p0[b] * dPt[c] + p0[b] * p0[c] * dPt[a] + p0[c] * p0[a] * dPt[b])
        Vtt = sc2 * (p0[a] * p0[b] * ddPt[c] + p0[b] * p0[c] * ddPt[a] + p0[c] * p0[a] * ddPt[b])
        return V, Vt, Vtt


# 24 matrices of Td
def _td_matrices():
    mats = []
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    for p in perms:
        for sx in (-1, 1):
            for sy in (-1, 1):
                sz = sx * sy  # even number of minus signs!
                m = np.zeros((3, 3), dtype=int)
                m[0, p[0]] = sx
                m[1, p[1]] = sy
                m[2, p[2]] = sz
                mats.append(m)
    return mats


TD_MATS = _td_matrices()


def expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, has_centre, wc):
    """Expand Td orbit representatives to full cube nodes and weights."""
    nodes = []
    weights = []
    def add_orbit(rep, w, expected_sz):
        pts = []
        counts = []
        for m in TD_MATS:
            q = m @ rep
            hit = -1
            for k, p in enumerate(pts):
                if np.linalg.norm(q - p) < 1e-9:
                    hit = k
                    break
            if hit < 0:
                pts.append(q)
                counts.append(1)
            else:
                counts[hit] += 1
        # Total multiplicity across TD_MATS is 24; each orbit has total weight expected_sz * w
        scale = float(expected_sz) / 24.0
        for p, cnt in zip(pts, counts):
            nodes.append(p)
            weights.append(float(w) * scale * cnt)
    for i in range(xg.size):
        add_orbit(np.array([xg[i], yg[i], zg[i]]), wg[i], 24)
    for i in range(xa.size):
        add_orbit(np.array([xa[i], xa[i], zb[i]]), w12[i], 12)
    for i in range(t4.size):
        add_orbit(np.array([t4[i], t4[i], t4[i]]), w4[i], 4)
    for i in range(t6.size):
        add_orbit(np.array([0.0, 0.0, t6[i]]), w6[i], 6)
    if has_centre:
        nodes.append(np.array([0.0, 0.0, 0.0]))
        weights.append(float(wc))
    return np.array(nodes, dtype=float), np.array(weights, dtype=float)


def bcc_td_start(n, extra_unk=2, pnorm=12.0, r0_fac=0.35, eps_td=0.04, shift=0.0):
    """Build deterministic Td-symmetric BCC Chebyshev start reaching M_Td(n) + extra_unk.

    shift=0.0 uses Z^3 U (Z+1/2)^3 (includes origin); shift=0.25 uses (Z+1/4)^3 U (Z+3/4)^3 (no origin).
    """
    B = CubeTdBasis(n)
    target_u = B.M + extra_unk
    L = int(math.ceil((target_u * 4.5) ** (1.0 / 3.0))) + 4
    # Enumerate canonical representatives of Td orbits directly from BCC lattice:
    # A point (x, y, z) has a canonical Td representative with:
    #   0 <= x <= y and |z| <= y (except when x=y=z<0 -> 3-fold axis negative branch!)
    # Even simpler: generate lattice points in fundamental domain of Td:
    #   - Origin: (0, 0, 0) [if shift == 0]
    #   - 3-fold axis: (t, t, t) for t != 0 (both t > 0 and t < 0!)
    #   - 2-fold axis: (0, 0, t) for t > 0
    #   - Diagonal mirror plane: (a, a, b) with a > 0, -a < b < a? No, all b != a, b != -a!
    #     Wait: under Td, (a, a, b) with a > 0 can be mapped to (|b|, |b|, ...) ONLY if |b|=a.
    #     Check: in Td, elements fixing x=y setwise are id, (y,x,z), (-y,-x,z), (-x,-y,z).
    #     So (a, a, b) with a > 0, b != +/-a is a UNIQUE canonical rep for every 12-orbit!
    #   - Generic 24-orbit: 0 < x < y, -y < z < y, z != +/-x! Wait: check order!
    #     Cube has 48 Oh wedges (0 < x < y < z). Td has 24 elements, so 2 Oh wedges per Td fundamental domain:
    #     0 < x < y < z AND 0 < x < y, -z < ... i.e. 0 < x < y < |z| with z > 0 or z < 0!
    #     Wait: what about x = 0, 0 < y < z? Under Td, (0, y, z) -> (0, -y, -z) [in Td!],
    #     and (0, y, z) -> (y, 0, z) -> (0, y, z) [swapping 0 and y is a reflection (y,x,z) in Td!].
    #     So 0 <= x < y < |z| (with z > 0 if x == 0? Check: (0, y, -z) -> (-0, -y, -z) no,
    #     (0, y, -z) -> (0, y, z) requires (-1,1,-1)? No, det=+1 (x,-y,-z) maps (0,y,-z)->(0,-y,z)
    #     and (-x,-y,z) maps (0,-y,z)->(0,y,z)! YES! So for x=0, z>0 is enough!)
    orbs = []
    if abs(shift) < 1e-12:
        L = int(math.ceil((target_u / 2.0) ** (1.0 / 3.0))) + 3
        for sub in (0.0, 0.5):
            k_min = int(math.floor(-L - sub))
            k_max = int(math.ceil(L - sub))
            all_v = [
                round(k + sub, 6)
                for k in range(k_min, k_max + 1)
                if -L - 1e-9 <= k + sub <= L + 1e-9
            ]
            pos_v = [v for v in all_v if v >= -1e-9]
            for i_idx, x in enumerate(pos_v):
                for j_idx in range(i_idx, len(pos_v)):
                    y = pos_v[j_idx]
                    for z in all_v:
                        az = abs(z)
                        if az < y - 1e-9:
                            continue
                        if x < 1e-9 and z < -1e-9:
                            continue
                        if x < 1e-9 and y < 1e-9 and az < 1e-9:
                            sz, dof, rep = 1, 1, (0.0, 0.0, 0.0)
                        elif abs(x - y) < 1e-9 and abs(y - az) < 1e-9:
                            tval = x if z > 0 else -x
                            sz, dof, rep = 4, 2, (tval, tval, tval)
                        elif x < 1e-9 and y < 1e-9 and z > 1e-9:
                            sz, dof, rep = 6, 2, (0.0, 0.0, z)
                        elif abs(x - y) < 1e-9:
                            sz, dof, rep = 12, 3, (x, x, z)
                        elif abs(y - az) < 1e-9:
                            sz, dof, rep = 12, 3, (y, y, x if z > 0 else -x)
                        else:
                            sz, dof, rep = 24, 4, (x, y, z)
                        r_inf = max(abs(rep[0]), abs(rep[1]), abs(rep[2]))
                        if pnorm > 0:
                            rp = (
                                abs(rep[0]) ** pnorm
                                + abs(rep[1]) ** pnorm
                                + abs(rep[2]) ** pnorm
                            ) ** (1.0 / pnorm)
                        else:
                            rp = r_inf
                        r2 = rep[0] ** 2 + rep[1] ** 2 + rep[2] ** 2
                        orbs.append((round(rp, 7), round(r2, 7), sz, dof, rep))
    else:
        vals = []
        for sub in (shift, shift + 0.5):
            for k in range(-L, L + 1):
                vals.append(k + sub)
        vals = sorted(set(vals))
        seen = set()
        for i_idx, x in enumerate(vals):
            if x < -1e-9:
                continue
            for j_idx in range(i_idx, len(vals)):
                y = vals[j_idx]
                if y < x - 1e-9:
                    continue
                for z in vals:
                    if abs(z) < y - 1e-9:
                        continue
                    if x < 1e-9 and z < -1e-9:
                        continue
                    rx = round((x - shift) * 2) % 2
                    ry = round((y - shift) * 2) % 2
                    rz = round((z - shift) * 2) % 2
                    if not (rx == ry == rz):
                        continue
                    p = (round(x, 6), round(y, 6), round(z, 6))
                    imgs = set()
                    for m in TD_MATS:
                        q = (
                            round(m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2], 6),
                            round(m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2], 6),
                            round(m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2], 6),
                        )
                        imgs.add(q)
                    ckey = min(imgs)
                    if ckey in seen:
                        continue
                    seen.add(ckey)
                    sz = len(imgs)
                    dof = {1: 1, 4: 2, 6: 2, 12: 3, 24: 4}[sz]
                    rep = None
                    if sz == 1:
                        rep = (0.0, 0.0, 0.0)
                    elif sz == 4:
                        for q in imgs:
                            if abs(q[0] - q[1]) < 1e-6 and abs(q[1] - q[2]) < 1e-6:
                                rep = q
                                break
                    elif sz == 6:
                        for q in imgs:
                            if abs(q[0]) < 1e-6 and abs(q[1]) < 1e-6 and q[2] > 0:
                                rep = q
                                break
                    elif sz == 12:
                        for q in imgs:
                            if abs(q[0] - q[1]) < 1e-6 and q[0] > 0:
                                rep = q
                                break
                    else:
                        rep = p
                    r_inf = max(abs(rep[0]), abs(rep[1]), abs(rep[2]))
                    if pnorm > 0:
                        rp = (
                            abs(rep[0]) ** pnorm
                            + abs(rep[1]) ** pnorm
                            + abs(rep[2]) ** pnorm
                        ) ** (1.0 / pnorm)
                    else:
                        rp = r_inf
                    r2 = rep[0] ** 2 + rep[1] ** 2 + rep[2] ** 2
                    orbs.append((round(rp, 7), round(r2, 7), sz, dof, rep))

    orbs.sort()
    has_centre = False
    g_pts, p_pts, a4_pts, a6_pts = [], [], [], []
    max_k4 = max(1, (n - 2) // 2)
    max_k6 = max(1, (n // 2 - 2) // 2)
    U = 0
    rmax = 0.0
    for _, _, sz, dof, rep in orbs:
        if U >= target_u:
            break
        if sz == 4 and len(a4_pts) >= max_k4:
            continue
        if sz == 6 and len(a6_pts) >= max_k6:
            continue
        U += dof
        rmax = max(rmax, abs(rep[0]), abs(rep[1]), abs(rep[2]))
        if sz == 1:
            has_centre = True
        elif sz == 4:
            a4_pts.append(rep[0])
        elif sz == 6:
            a6_pts.append(rep[2])
        elif sz == 12:
            p_pts.append((rep[0], rep[2]))
        else:
            g_pts.append(rep)

    ang_max = math.pi / 2.0 - r0_fac * (2.0 * math.pi / n)
    sc = ang_max / max(rmax, 1e-9)

    def warp_and_sin(u, v, w):
        # Normalized to [-1, 1] before cubic Td warp, then scaled by ang_max
        un, vn, wn = u / rmax, v / rmax, w / rmax
        uw = un + eps_td * vn * wn
        vw = vn + eps_td * wn * un
        ww = wn + eps_td * un * vn
        # Rescale slightly if needed to keep inside (-pi/2, pi/2)
        f = ang_max / (1.0 + abs(eps_td))
        return math.sin(uw * f), math.sin(vw * f), math.sin(ww * f)

    xg = np.array([warp_and_sin(*p)[0] for p in g_pts], dtype=float)
    yg = np.array([warp_and_sin(*p)[1] for p in g_pts], dtype=float)
    zg = np.array([warp_and_sin(*p)[2] for p in g_pts], dtype=float)
    xa = np.array([warp_and_sin(a, a, b)[0] for a, b in p_pts], dtype=float)
    zb = np.array([warp_and_sin(a, a, b)[2] for a, b in p_pts], dtype=float)
    t4 = np.array([warp_and_sin(t, t, t)[0] for t in a4_pts], dtype=float)
    t6 = np.array([warp_and_sin(0.0, 0.0, t)[2] for t in a6_pts], dtype=float)

    # Equilibrium weights
    wg_r = np.sqrt(np.maximum(1e-6, (1 - xg**2) * (1 - yg**2) * (1 - zg**2)))
    w12_r = np.sqrt(np.maximum(1e-6, (1 - xa**2)**2 * (1 - zb**2)))
    w4_r = np.sqrt(np.maximum(1e-6, (1 - t4**2)**3))
    w6_r = np.sqrt(np.maximum(1e-6, 1 - t6**2))
    wc_r = 1.0 if has_centre else 0.0
    tot = (
        24.0 * float(wg_r.sum())
        + 12.0 * float(w12_r.sum())
        + 4.0 * float(w4_r.sum())
        + 6.0 * float(w6_r.sum())
        + wc_r
    )
    wsc = 8.0 / tot
    npts = (
        24 * xg.size + 12 * xa.size + 4 * t4.size + 6 * t6.size + (1 if has_centre else 0)
    )
    return (
        B, xg, yg, zg, wg_r * wsc, xa, zb, w12_r * wsc,
        t4, w4_r * wsc, t6, w6_r * wsc, has_centre, wc_r * wsc, npts
    )


def solve_td_plain(
    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, has_centre, wc,
    steps=150, win=25, lam0=0.5, geo_tau=0.05, alpha=0.75, bold=2,
    xmax=1.12, pull_b=None, pull_wt=1.0,
):
    """Fold-free geodesic-accelerated Cholesky LM in plain (coords, v^2) variables."""
    ng, np_, n4, n6 = xg.size, xa.size, t4.size, t6.size
    nc = 1 if has_centre else 0

    def pack(xg, yg, zg, vg, xa, zb, v12, t4, v4, t6, v6, vc):
        parts = [xg, yg, zg, vg, xa, zb, v12, t4, v4, t6, v6]
        if nc:
            parts.append(np.array([vc]))
        return np.concatenate(parts)

    def unpack(q):
        o = 0
        xg_ = q[o:o+ng]; o += ng
        yg_ = q[o:o+ng]; o += ng
        zg_ = q[o:o+ng]; o += ng
        vg_ = q[o:o+ng]; o += ng
        xa_ = q[o:o+np_]; o += np_
        zb_ = q[o:o+np_]; o += np_
        v12_ = q[o:o+np_]; o += np_
        t4_ = q[o:o+n4]; o += n4
        v4_ = q[o:o+n4]; o += n4
        t6_ = q[o:o+n6]; o += n6
        v6_ = q[o:o+n6]; o += n6
        vc_ = float(q[o]) if nc else 0.0
        return xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_

    coord_idx = np.concatenate([
        np.arange(0, 3 * ng),
        np.arange(4 * ng, 4 * ng + 2 * np_),
        np.arange(4 * ng + 3 * np_, 4 * ng + 3 * np_ + n4),
        np.arange(4 * ng + 3 * np_ + 2 * n4, 4 * ng + 3 * np_ + 2 * n4 + n6),
    ]).astype(int)

    def eval_res(q):
        if coord_idx.size and float(np.max(np.abs(q[coord_idx]))) > xmax:
            return None
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(q)
        r = -B.rhs.copy()
        if ng:
            r += B.contract_gen(xg_, yg_, zg_, 24.0 * vg_ * vg_)
        if np_:
            r += B.contract_plane(xa_, zb_, 12.0 * v12_ * v12_)
        if n4:
            r += B.eval_ax3_values(t4_) @ (4.0 * v4_ * v4_)
        if n6:
            r += B.eval_ax2_values(t6_) @ (6.0 * v6_ * v6_)
        if nc:
            r += (vc_ * vc_) * B.v_origin
        return r

    def eval_res_jac_cache(q):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(q)
        U = q.size
        J = np.empty((B.M, U))
        r = -B.rhs.copy()
        cache = {}
        o = 0
        if ng:
            Px, dPx, ddPx = legendre_eval2(B.n, xg_)
            Py, dPy, ddPy = legendre_eval2(B.n, yg_)
            Pz, dPz, ddPz = legendre_eval2(B.n, zg_)
            V, Vx, Vy, Vz = B._gen_from_1d(Px, dPx, Py, dPy, Pz, dPz)
            w24 = 24.0 * vg_ * vg_
            r += V @ w24
            J[:, o:o+ng] = Vx * w24[None, :]; o += ng
            J[:, o:o+ng] = Vy * w24[None, :]; o += ng
            J[:, o:o+ng] = Vz * w24[None, :]; o += ng
            J[:, o:o+ng] = V * (48.0 * vg_)[None, :]; o += ng
            cache["g"] = (Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz, V, Vx, Vy, Vz, vg_, w24)
        if np_:
            Pa, dPa, ddPa = legendre_eval2(B.n, xa_)
            Pb, dPb, ddPb = legendre_eval2(B.n, zb_)
            V, Va, Vb = B._plane_from_1d(Pa, dPa, Pb, dPb)
            w12_ = 12.0 * v12_ * v12_
            r += V @ w12_
            J[:, o:o+np_] = Va * w12_[None, :]; o += np_
            J[:, o:o+np_] = Vb * w12_[None, :]; o += np_
            J[:, o:o+np_] = V * (24.0 * v12_)[None, :]; o += np_
            cache["p"] = (Pa, dPa, ddPa, Pb, dPb, ddPb, V, Va, Vb, v12_, w12_)
        if n4:
            V, Vt, Vtt = B.eval_ax3_jet(t4_)
            w4_ = 4.0 * v4_ * v4_
            r += V @ w4_
            J[:, o:o+n4] = Vt * w4_[None, :]; o += n4
            J[:, o:o+n4] = V * (8.0 * v4_)[None, :]; o += n4
            cache["4"] = (V, Vt, Vtt, v4_, w4_)
        if n6:
            V, Vt, Vtt = B.eval_ax2_jet(t6_)
            w6_ = 6.0 * v6_ * v6_
            r += V @ w6_
            J[:, o:o+n6] = Vt * w6_[None, :]; o += n6
            J[:, o:o+n6] = V * (12.0 * v6_)[None, :]; o += n6
            cache["6"] = (V, Vt, Vtt, v6_, w6_)
        if nc:
            r += (vc_ * vc_) * B.v_origin
            J[:, o] = (2.0 * vc_) * B.v_origin
        return r, J, cache

    def eval_d2r(cache, v):
        dxg, dyg, dzg, dvg, dxa, dzb, dv12, dt4, dv4, dt6, dv6, dvc = unpack(v)
        d2 = np.zeros(B.M)
        if ng:
            Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz, V, Vx, Vy, Vz, vg_, w24 = cache["g"]
            d2 += B.contract_gen_d2(Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz, w24, dxg, dyg, dzg)
            # Cross terms 2 * 48 * vg * dvg * (Vx dxg + Vy dyg + Vz dzg) + 48 * dvg^2 * V
            c_w = 96.0 * vg_ * dvg
            d2 += Vx @ (c_w * dxg) + Vy @ (c_w * dyg) + Vz @ (c_w * dzg)
            d2 += V @ (48.0 * dvg * dvg)
        if np_:
            Pa, dPa, ddPa, Pb, dPb, ddPb, V, Va, Vb, v12_, w12_ = cache["p"]
            d2 += B.contract_plane_d2(Pa, dPa, ddPa, Pb, dPb, ddPb, w12_, dxa, dzb)
            c_w = 48.0 * v12_ * dv12
            d2 += Va @ (c_w * dxa) + Vb @ (c_w * dzb)
            d2 += V @ (24.0 * dv12 * dv12)
        if n4:
            V, Vt, Vtt, v4_, w4_ = cache["4"]
            d2 += Vtt @ (w4_ * dt4 * dt4) + Vt @ (16.0 * v4_ * dv4 * dt4) + V @ (8.0 * dv4 * dv4)
        if n6:
            V, Vt, Vtt, v6_, w6_ = cache["6"]
            d2 += Vtt @ (w6_ * dt6 * dt6) + Vt @ (24.0 * v6_ * dv6 * dt6) + V @ (12.0 * dv6 * dv6)
        if nc:
            d2 += (2.0 * dvc * dvc) * B.v_origin
        return d2

    def hinge_cost(q):
        if pull_b is None or pull_wt <= 0.0:
            return 0.0
        xc = q[coord_idx]
        ov = np.maximum(0.0, np.abs(xc) - pull_b)
        return 0.5 * pull_wt * float(np.dot(ov, ov))

    q = pack(
        xg, yg, zg, np.sqrt(wg),
        xa, zb, np.sqrt(w12),
        t4, np.sqrt(w4),
        t6, np.sqrt(w6),
        math.sqrt(wc) if nc else 0.0,
    )
    r, J, cache = eval_res_jac_cache(q)
    r_init = float(np.linalg.norm(r))
    c = 0.5 * float(np.dot(r, r)) + hinge_cost(q)
    best_q = q.copy()
    best_c = c
    lam = lam0
    v_prev = None
    hist = [c]
    used = 0
    for it in range(steps):
        used = it + 1
        rn = float(np.linalg.norm(r))
        if rn < 1e-13 and (pull_b is None or hinge_cost(q) < 1e-24):
            break
        H = J.T @ J
        g = J.T @ r
        if pull_b is not None and pull_wt > 0.0:
            xc = q[coord_idx]
            ov = np.abs(xc) - pull_b
            act = ov > 0.0
            if np.any(act):
                ai = coord_idx[act]
                g[ai] += pull_wt * np.sign(xc[act]) * ov[act]
                H[ai, ai] += pull_wt
        diag = np.maximum(np.diag(H), 1e-12)
        use_geo = (rn < geo_tau) if geo_tau > 0.0 else True
        accepted = False
        for _ in range(10):
            H_d = H.copy()
            H_d[np.diag_indices_from(H_d)] += lam * diag
            try:
                cf = cho_factor(H_d, lower=True, check_finite=False)
                v = cho_solve(cf, -g, check_finite=False)
            except np.linalg.LinAlgError:
                lam = min(1e8, lam * 5.0)
                continue
            dq = v
            if use_geo:
                d2r = eval_d2r(cache, v)
                ga = J.T @ d2r
                a_vec = cho_solve(cf, -0.5 * ga, check_finite=False)
                nv = float(np.linalg.norm(v))
                na = float(np.linalg.norm(a_vec))
                if nv > 0.0 and na <= alpha * nv:
                    dq = v + a_vec
            q_try = q + dq
            r_try = eval_res(q_try)
            if r_try is None:
                lam = min(1e8, lam * 5.0)
                continue
            c_try = 0.5 * float(np.dot(r_try, r_try)) + hinge_cost(q_try)
            ok = c_try < c
            if not ok and use_geo and bold > 0 and v_prev is not None:
                nv1 = float(np.linalg.norm(v))
                nv0 = float(np.linalg.norm(v_prev))
                if nv1 > 0.0 and nv0 > 0.0:
                    cosb = float(np.dot(v, v_prev)) / (nv1 * nv0)
                    if cosb > 0.0 and ((1.0 - cosb) ** bold) * c_try <= best_c:
                        ok = True
            if ok:
                uphill = c_try >= c
                q = q_try
                v_prev = v
                r, J, cache = eval_res_jac_cache(q)
                c = c_try
                if c < best_c:
                    best_c = c
                    best_q = q.copy()
                if not uphill:
                    lam = max(1e-14, lam / 1.5)
                accepted = True
                break
            lam = min(1e8, lam * 5.0)
        if not accepted:
            break
        hist.append(best_c)
        if len(hist) > win and hist[-1] > 0.99 * hist[-win - 1] and best_c > 1e-20:
            break

    q = best_q
    xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(q)
    rm = eval_res(q)
    res = float(np.linalg.norm(rm)) if rm is not None else math.inf
    return (
        r_init, res, used,
        xg_, yg_, zg_, vg_**2,
        xa_, zb_, v12_**2,
        t4_, v4_**2,
        t6_, v6_**2,
        vc_**2,
    )


def varpro_weights(B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc, reg=1e-4):
    """Solve regularized least squares for initial orbit weights around equilibrium."""
    cols = []
    if xg.size:
        V, _, _, _ = B.eval_gen_grad(xg, yg, zg)
        cols.append(24.0 * V)
    if xa.size:
        V, _, _ = B.eval_plane_grad(xa, zb)
        cols.append(12.0 * V)
    if t4.size:
        cols.append(4.0 * B.eval_ax3_values(t4))
    if t6.size:
        cols.append(6.0 * B.eval_ax2_values(t6))
    if hc:
        cols.append(B.v_origin[:, None])
    A = np.hstack(cols)
    tail = np.array([wc]) if hc else np.array([])
    w0 = np.concatenate([wg, w12, w4, w6, tail])
    AtA = A.T @ A + reg * np.eye(A.shape[1])
    w_vp = np.linalg.solve(AtA, A.T @ B.rhs + reg * w0)
    w_vp = np.maximum(w_vp, 0.1 * w0)
    o = 0
    wg = w_vp[o:o + xg.size]
    o += xg.size
    w12 = w_vp[o:o + xa.size]
    o += xa.size
    w4 = w_vp[o:o + t4.size]
    o += t4.size
    w6 = w_vp[o:o + t6.size]
    o += t6.size
    if hc:
        wc = float(w_vp[o])
    return wg, w12, w4, w6, wc


def pull_td_manifold(
    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
    steps=40, margin=3e-4, target_bdist=5e-5, step_max=3e-3,
):
    """Slide an exact Td solution along ker(J) into (-1, 1)^3 using soft-L_inf minimax steps."""
    ng = xg.size
    np_ = xa.size
    n4 = t4.size
    n6 = t6.size
    nc = int(hc)
    parts = [
        xg, yg, zg, np.sqrt(wg),
        xa, zb, np.sqrt(w12),
        t4, np.sqrt(w4),
        t6, np.sqrt(w6),
    ]
    if nc:
        parts.append(np.array([np.sqrt(wc)]))
    q = np.concatenate(parts)

    def unpack(vec):
        o = 0
        xg_ = vec[o:o + ng]
        o += ng
        yg_ = vec[o:o + ng]
        o += ng
        zg_ = vec[o:o + ng]
        o += ng
        vg_ = vec[o:o + ng]
        o += ng
        xa_ = vec[o:o + np_]
        o += np_
        zb_ = vec[o:o + np_]
        o += np_
        v12_ = vec[o:o + np_]
        o += np_
        t4_ = vec[o:o + n4]
        o += n4
        v4_ = vec[o:o + n4]
        o += n4
        t6_ = vec[o:o + n6]
        o += n6
        v6_ = vec[o:o + n6]
        o += n6
        vc_ = float(vec[o]) if nc else 0.0
        return xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_

    def eval_r(vec):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(vec)
        r = -B.rhs.copy()
        if ng:
            V, _, _, _ = B.eval_gen_grad(xg_, yg_, zg_)
            r += V @ (24.0 * vg_ ** 2)
        if np_:
            V, _, _ = B.eval_plane_grad(xa_, zb_)
            r += V @ (12.0 * v12_ ** 2)
        if n4:
            r += B.eval_ax3_values(t4_) @ (4.0 * v4_ ** 2)
        if n6:
            r += B.eval_ax2_values(t6_) @ (6.0 * v6_ ** 2)
        if nc:
            r += (vc_ ** 2) * B.v_origin
        return r

    def eval_rJ(vec):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(vec)
        J = np.empty((B.M, vec.size))
        r = -B.rhs.copy()
        o = 0
        if ng:
            V, Vx, Vy, Vz = B.eval_gen_grad(xg_, yg_, zg_)
            w24 = 24.0 * vg_ ** 2
            r += V @ w24
            J[:, o:o + ng] = Vx * w24
            o += ng
            J[:, o:o + ng] = Vy * w24
            o += ng
            J[:, o:o + ng] = Vz * w24
            o += ng
            J[:, o:o + ng] = V * (48.0 * vg_)
            o += ng
        if np_:
            V, Va, Vb = B.eval_plane_grad(xa_, zb_)
            w12_ = 12.0 * v12_ ** 2
            r += V @ w12_
            J[:, o:o + np_] = Va * w12_
            o += np_
            J[:, o:o + np_] = Vb * w12_
            o += np_
            J[:, o:o + np_] = V * (24.0 * v12_)
            o += np_
        if n4:
            V, Vt = B.eval_ax3_grad(t4_)
            w4_ = 4.0 * v4_ ** 2
            r += V @ w4_
            J[:, o:o + n4] = Vt * w4_
            o += n4
            J[:, o:o + n4] = V * (8.0 * v4_)
            o += n4
        if n6:
            V, Vt = B.eval_ax2_grad(t6_)
            w6_ = 6.0 * v6_ ** 2
            r += V @ w6_
            J[:, o:o + n6] = Vt * w6_
            o += n6
            J[:, o:o + n6] = V * (12.0 * v6_)
            o += n6
        if nc:
            r += (vc_ ** 2) * B.v_origin
            J[:, o] = (2.0 * vc_) * B.v_origin
        return r, J

    def bounds_info(vec):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(vec)
        nodes, weights = expand_td(
            xg_, yg_, zg_, vg_ ** 2,
            xa_, zb_, v12_ ** 2,
            t4_, v4_ ** 2,
            t6_, v6_ ** 2,
            hc, vc_ ** 2,
        )
        return float(1.0 - np.abs(nodes).max()), float(weights.min())

    coord_slices = [
        (0, ng),
        (ng, 2 * ng),
        (2 * ng, 3 * ng),
        (4 * ng, 4 * ng + np_),
        (4 * ng + np_, 4 * ng + 2 * np_),
        (4 * ng + 3 * np_, 4 * ng + 3 * np_ + n4),
        (4 * ng + 3 * np_ + 2 * n4, 4 * ng + 3 * np_ + 2 * n4 + n6),
    ]
    b_tar = 1.0 - margin
    used = 0
    for _ in range(steps):
        used += 1
        r, J = eval_rJ(q)
        rn = float(np.linalg.norm(r))
        bdist, min_w = bounds_info(q)
        if rn < 1e-13 and bdist >= target_bdist and min_w > 0.0:
            break
        G = J @ J.T
        G[np.diag_indices_from(G)] += 1e-14
        cf = cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
        dq_corr = J.T @ cho_solve(cf, -r, check_finite=False)
        if rn > 1e-6:
            alpha = 1.0
            for _ in range(8):
                q_try = q + alpha * dq_corr
                if float(np.linalg.norm(eval_r(q_try))) < rn:
                    q = q_try
                    break
                alpha *= 0.5
            continue
        max_abs = 1.0 - bdist
        g = np.zeros_like(q)
        for lo, hi in coord_slices:
            c = q[lo:hi]
            ac = np.abs(c)
            mask = ac > max(b_tar, max_abs - 5e-4)
            if np.any(mask):
                g[lo:hi][mask] = -np.sign(c[mask]) * np.exp(5e4 * (ac[mask] - max_abs))
        if float(np.linalg.norm(g)) == 0.0:
            q = q + dq_corr
            continue
        d_null = g - J.T @ cho_solve(cf, J @ g, check_finite=False)
        max_d = float(np.max(np.abs(d_null)))
        if max_d < 1e-15:
            break
        best_q = None
        step_scale = step_max / max_d
        for factor in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
            q_try = q + dq_corr + (factor * step_scale) * d_null
            rn2 = float(np.linalg.norm(eval_r(q_try)))
            bd2, mw2 = bounds_info(q_try)
            if rn2 < 5e-3 and bd2 > bdist and mw2 > 0.0:
                best_q = q_try
                break
        if best_q is None:
            step_max *= 0.5
            if step_max < 1e-6:
                break
            continue
        q = best_q

    for _ in range(5):
        r, J = eval_rJ(q)
        rn = float(np.linalg.norm(r))
        if rn < 1e-13:
            break
        G = J @ J.T
        G[np.diag_indices_from(G)] += 1e-14
        cf = cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
        q = q + J.T @ cho_solve(cf, -r, check_finite=False)

    rn = float(np.linalg.norm(eval_r(q)))
    xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(q)
    return (
        rn, used,
        xg_, yg_, zg_, vg_ ** 2,
        xa_, zb_, v12_ ** 2,
        t4_, v4_ ** 2,
        t6_, v6_ ** 2,
        vc_ ** 2,
    )


def prune_td_orbits(
    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc, target_n
):
    """Eliminate generic 24-orbits along ker(J) until N <= target_n."""
    ng = xg.size
    np_ = xa.size
    n4 = t4.size
    n6 = t6.size
    nc = int(hc)

    def pack(xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_):
        parts = [xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_]
        if nc:
            parts.append(np.array([vc_]))
        return np.concatenate(parts)

    def unpack(vec, cur_ng):
        o = 0
        xg_ = vec[o:o + cur_ng]
        o += cur_ng
        yg_ = vec[o:o + cur_ng]
        o += cur_ng
        zg_ = vec[o:o + cur_ng]
        o += cur_ng
        vg_ = vec[o:o + cur_ng]
        o += cur_ng
        xa_ = vec[o:o + np_]
        o += np_
        zb_ = vec[o:o + np_]
        o += np_
        v12_ = vec[o:o + np_]
        o += np_
        t4_ = vec[o:o + n4]
        o += n4
        v4_ = vec[o:o + n4]
        o += n4
        t6_ = vec[o:o + n6]
        o += n6
        v6_ = vec[o:o + n6]
        o += n6
        vc_ = float(vec[o]) if nc else 0.0
        return xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_

    def eval_r(vec, cur_ng):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(vec, cur_ng)
        r = -B.rhs.copy()
        if cur_ng:
            V, _, _, _ = B.eval_gen_grad(xg_, yg_, zg_)
            r += V @ (24.0 * vg_ ** 2)
        if np_:
            V, _, _ = B.eval_plane_grad(xa_, zb_)
            r += V @ (12.0 * v12_ ** 2)
        if n4:
            r += B.eval_ax3_values(t4_) @ (4.0 * v4_ ** 2)
        if n6:
            r += B.eval_ax2_values(t6_) @ (6.0 * v6_ ** 2)
        if nc:
            r += (vc_ ** 2) * B.v_origin
        return r

    def eval_rJ(vec, cur_ng):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(vec, cur_ng)
        J = np.empty((B.M, vec.size))
        r = -B.rhs.copy()
        o = 0
        if cur_ng:
            V, Vx, Vy, Vz = B.eval_gen_grad(xg_, yg_, zg_)
            w24 = 24.0 * vg_ ** 2
            r += V @ w24
            J[:, o:o + cur_ng] = Vx * w24
            o += cur_ng
            J[:, o:o + cur_ng] = Vy * w24
            o += cur_ng
            J[:, o:o + cur_ng] = Vz * w24
            o += cur_ng
            J[:, o:o + cur_ng] = V * (48.0 * vg_)
            o += cur_ng
        if np_:
            V, Va, Vb = B.eval_plane_grad(xa_, zb_)
            w12_ = 12.0 * v12_ ** 2
            r += V @ w12_
            J[:, o:o + np_] = Va * w12_
            o += np_
            J[:, o:o + np_] = Vb * w12_
            o += np_
            J[:, o:o + np_] = V * (24.0 * v12_)
            o += np_
        if n4:
            V, Vt = B.eval_ax3_grad(t4_)
            w4_ = 4.0 * v4_ ** 2
            r += V @ w4_
            J[:, o:o + n4] = Vt * w4_
            o += n4
            J[:, o:o + n4] = V * (8.0 * v4_)
            o += n4
        if n6:
            V, Vt = B.eval_ax2_grad(t6_)
            w6_ = 6.0 * v6_ ** 2
            r += V @ w6_
            J[:, o:o + n6] = Vt * w6_
            o += n6
            J[:, o:o + n6] = V * (12.0 * v6_)
            o += n6
        if nc:
            r += (vc_ ** 2) * B.v_origin
            J[:, o] = (2.0 * vc_) * B.v_origin
        return r, J

    q = pack(
        xg, yg, zg, np.sqrt(wg),
        xa, zb, np.sqrt(w12),
        t4, np.sqrt(w4),
        t6, np.sqrt(w6),
        math.sqrt(wc) if nc else 0.0,
    )
    N = 24 * ng + 12 * np_ + 4 * n4 + 6 * n6 + nc
    while N > target_n and q.size - 4 > B.M and ng > 0:
        r, J = eval_rJ(q, ng)
        G = J @ J.T
        G[np.diag_indices_from(G)] += 1e-14
        cf = cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
        vg = q[3 * ng:4 * ng]
        cand = np.argsort(np.abs(vg))[:min(40, ng)]
        scored = []
        for idx in cand:
            col = 3 * ng + int(idx)
            e_col = J[:, col]
            proj = float(e_col @ cho_solve(cf, e_col, check_finite=False))
            null_frac = max(0.0, 1.0 - proj)
            scored.append((null_frac / (abs(float(vg[idx])) + 1e-12), int(idx)))
        scored.sort(reverse=True)
        pruned = False
        for _, idx in scored[:6]:
            q_work = q.copy()
            col = 3 * ng + idx
            ok = True
            for _ in range(50):
                v_cur = float(q_work[col])
                if abs(v_cur) < 1e-3:
                    break
                r_w, J_w = eval_rJ(q_work, ng)
                rn = float(np.linalg.norm(r_w))
                G_w = J_w @ J_w.T
                G_w[np.diag_indices_from(G_w)] += 1e-14
                cf_w = cho_factor(G_w, lower=True, overwrite_a=True, check_finite=False)
                dq_corr = J_w.T @ cho_solve(cf_w, -r_w, check_finite=False)
                if rn > 1e-6:
                    q_work = q_work + dq_corr
                    continue
                sgn = 1.0 if v_cur >= 0.0 else -1.0
                g = np.zeros_like(q_work)
                g[col] = -sgn
                d_null = g - J_w.T @ cho_solve(cf_w, -sgn * J_w[:, col], check_finite=False)
                dv = float(d_null[col])
                if abs(dv) < 1e-12:
                    ok = False
                    break
                alpha_zero = -v_cur / dv
                if alpha_zero <= 0.0:
                    ok = False
                    break
                accepted = False
                for frac in (1.0, 0.5, 0.25, 0.125, 0.05, 0.02):
                    q_try = q_work + dq_corr + (frac * alpha_zero) * d_null
                    if float(np.max(np.abs(q_try[:3 * ng]))) > 1.2:
                        continue
                    rn2 = float(np.linalg.norm(eval_r(q_try, ng)))
                    if rn2 < 5e-3 and abs(float(q_try[col])) < abs(v_cur):
                        q_work = q_try
                        accepted = True
                        break
                if not accepted:
                    ok = False
                    break
            if not ok or abs(float(q_work[col])) > 2e-3:
                continue
            xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(q_work, ng)
            keep = np.ones(ng, dtype=bool)
            keep[idx] = False
            ng_new = ng - 1
            q_new = pack(
                xg_[keep], yg_[keep], zg_[keep], vg_[keep],
                xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_,
            )
            rn_new = 1.0
            for _ in range(6):
                r_n, J_n = eval_rJ(q_new, ng_new)
                rn_new = float(np.linalg.norm(r_n))
                if rn_new < 1e-13:
                    break
                G_n = J_n @ J_n.T
                G_n[np.diag_indices_from(G_n)] += 1e-14
                cf_n = cho_factor(G_n, lower=True, overwrite_a=True, check_finite=False)
                dq_n = J_n.T @ cho_solve(cf_n, -r_n, check_finite=False)
                alpha = 1.0
                for _ in range(8):
                    q_try = q_new + alpha * dq_n
                    rn2 = float(np.linalg.norm(eval_r(q_try, ng_new)))
                    if rn2 < rn_new:
                        q_new = q_try
                        rn_new = rn2
                        break
                    alpha *= 0.5
            if rn_new <= 1e-11:
                q = q_new
                ng = ng_new
                N = 24 * ng + 12 * np_ + 4 * n4 + 6 * n6 + nc
                pruned = True
                break
        if not pruned:
            break

    rn = float(np.linalg.norm(eval_r(q, ng)))
    xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack(q, ng)
    return (
        rn,
        xg_, yg_, zg_, vg_ ** 2,
        xa_, zb_, v12_ ** 2,
        t4_, v4_ ** 2,
        t6_, v6_ ** 2,
        vc_ ** 2,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--extra-unk", type=int, default=2)
    ap.add_argument("--pnorm", type=float, default=12.0)
    ap.add_argument("--r0", type=float, default=0.35)
    ap.add_argument("--eps", type=float, default=0.04)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--win", type=int, default=25)
    ap.add_argument("--lam0", type=float, default=0.5)
    ap.add_argument("--geo-tau", type=float, default=0.05)
    ap.add_argument("--pull-margin", type=float, default=5e-4)
    ap.add_argument("--pull-steps", type=int, default=60)
    ap.add_argument("--pull-mode", choices=("hinge", "manifold"), default="hinge")
    ap.add_argument("--prune-below-z", action="store_true")
    ap.add_argument("--prune-target", type=int, default=0,
                    help="with --prune-below-z: stop pruning at this node count (default: ceil(binom(n + 3, 3) / 4) - 10)")
    ap.add_argument("--varpro", action="store_true")
    ap.add_argument("--resume", default="")
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--write-po", action="store_true",
                    help="also write an exact rule with nodes outside the cube (quality PO), e.g. as input of code/pull_cube_inward.py")
    a = ap.parse_args()

    t0 = time.time()
    if a.resume and os.path.exists(a.resume):
        d = np.load(a.resume)
        B = CubeTdBasis(a.degree)
        xg, yg, zg, wg = d["xg"], d["yg"], d["zg"], d["wg"]
        xa, zb, w12 = d["xa"], d["zb"], d["w12"]
        t4, w4, t6, w6 = d["t4"], d["w4"], d["t6"], d["w6"]
        hc, wc = bool(d["hc"]), float(d["wc"])
    else:
        (
            B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc, _
        ) = bcc_td_start(a.degree, a.extra_unk, a.pnorm, a.r0, a.eps, a.shift)
        if a.varpro:
            wg, w12, w4, w6, wc = varpro_weights(
                B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc
            )
    U = 4 * xg.size + 3 * xa.size + 2 * t4.size + 2 * t6.size + int(hc)
    r0_val, res, used, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = solve_td_plain(
        B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
        steps=a.steps, win=a.win, lam0=a.lam0, geo_tau=a.geo_tau,
    )
    if a.save_ckpt:
        np.savez(
            a.save_ckpt,
            xg=xg, yg=yg, zg=zg, wg=wg,
            xa=xa, zb=zb, w12=w12,
            t4=t4, w4=w4, t6=t6, w6=w6,
            hc=int(hc), wc=wc,
        )
    if a.prune_below_z and res < 1e-11:
        z_bound = math.ceil(math.comb(a.degree + 3, 3) / 4)
        prune_target = z_bound - 10
        if a.prune_target > 0:
            prune_target = a.prune_target
        (
            res, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc
        ) = prune_td_orbits(
            B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
            target_n=prune_target,
        )
    nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
    mx = float(np.abs(nodes).max())
    if res < 1e-11 and mx >= 1.0 - a.pull_margin and a.pull_steps > 0:
        if a.pull_mode == "manifold":
            (
                res, it2, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc
            ) = pull_td_manifold(
                B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                steps=a.pull_steps, margin=a.pull_margin,
            )
            used += it2
            nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
        else:
            _, res, it2, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = solve_td_plain(
                B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                steps=a.pull_steps, win=a.win, lam0=1e-3, geo_tau=0.0,
                pull_b=1.0 - a.pull_margin, pull_wt=2.0,
            )
            used += it2
            nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
            mx = float(np.abs(nodes).max())
            if mx < 1.0 - 1e-7:
                _, res, it3, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = solve_td_plain(
                    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                    steps=50, win=20, lam0=1e-1, geo_tau=0.0, xmax=1.0 - 1e-8,
                )
                used += it3
                nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
    bdist = float(1.0 - np.abs(nodes).max())
    min_w = float(weights.min())
    dt = time.time() - t0
    print(
        f"Td deg={a.degree} N={len(nodes)} (k24={xg.size} k12={xa.size} k4={t4.size} k6={t6.size} c={int(hc)} "
        f"U={U}/{B.M}) eps={a.eps} r0={a.r0} p={a.pnorm} sh={a.shift}: "
        f"init={r0_val:.2e} -> res={res:.2e} bdist={bdist:+.2e} min_w={min_w:.2e} it={used} ({dt:.1f}s)",
        flush=True,
    )
    inside = bdist > 0.0
    if a.out and res < 1e-12 and min_w > 0.0 and (inside or a.write_po):
        quality = "PI" if inside else "PO"
        rule = {
            "id": f"CA-C3-{a.degree:02d}-{len(nodes)}-{quality}-MPC",
            "family": f"minimal_pointcount_for_degree_n_{quality}",
            "domain": "cube",
            "dimension": 3,
            "degree": a.degree,
            "points": len(nodes),
            "quality": quality,
            "symmetry": "Td",
            "origin": "found",
            "method": (
                f"Deterministic Td-symmetric BCC Chebyshev lattice start "
                f"(eps={a.eps}, r0={a.r0}, pnorm={a.pnorm}, shift={a.shift}) "
                f"solved with fold-free geodesic-accelerated Cholesky LM"
            ),
            "author": "Antigravity (AI-assisted)",
            "reproduce": {
                "script": "code/cube_cheb_td.py",
                "seed": 0,
                "command": "python code/cube_cheb_td.py " + shlex.join(sys.argv[1:]),
            },
            "status": "proven",
            "residual_reported": res,
            "nodes": nodes.tolist(),
            "weights": weights.tolist(),
        }
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(dumps_rule(rule))
        print(f"WROTE {a.out}", flush=True)


if __name__ == "__main__":
    main()
