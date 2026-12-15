#!/usr/bin/env python3
"""GPU-accelerated (PyTorch FP64) Td-symmetric BCC Chebyshev-lattice cube solver.

Accelerates code/cube_cheb_td.py on CUDA GPUs (such as NVIDIA A100 with FP64
Tensor Cores) in strict IEEE-754 double precision. All 1D Legendre jets,
pair-factored Td basis contractions, Jacobian assembly, normal-equation GEMM
(H = J^T J), cuSOLVER Cholesky solves, geodesic acceleration, variable-projection
weight initialization, manifold inward pulling, and optional generic-orbit pruning
run on GPU.

Supports single-run deterministic solves as well as multi-parameter sweeps
(--eps-list, --r0-list, --extra-unk-list, --pnorms) reusing the GPU basis.

Usage:
    python code_gpu/cube_cheb_td_gpu.py --degree 66 --extra-unk 60 --eps -0.0092 --r0 0.35 --pnorm 12 --varpro --pull-mode manifold --out rule.json
"""
import argparse
import math
import os
import shlex
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for extra_dir in (os.path.join(ROOT, "code"), os.path.join(ROOT, "tools")):
    if extra_dir not in sys.path:
        sys.path.insert(0, extra_dir)

from cube_cheb_td import bcc_td_start
from cube_cheb_td import expand_td
from rule_io import dumps_rule


def resolve_device(device_name):
    """Return the requested PyTorch device."""
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    dev = torch.device(device_name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return dev


def legendre_values_t(n, x, sc):
    """Evaluate orthonormal Legendre polynomials P_0..P_n on GPU."""
    count = x.numel()
    P = torch.empty((n + 1, count), dtype=torch.float64, device=x.device)
    P[0].fill_(1.0)
    if n >= 1:
        P[1].copy_(x)
    for k in range(2, n + 1):
        c1 = (2 * k - 1) / float(k)
        c2 = (k - 1) / float(k)
        P[k] = c1 * x * P[k - 1] - c2 * P[k - 2]
    return P * sc


def legendre_eval1_t(n, x, sc):
    """Evaluate orthonormal P_k(x) and P'_k(x) on GPU."""
    count = x.numel()
    P = torch.empty((n + 1, count), dtype=torch.float64, device=x.device)
    dP = torch.empty((n + 1, count), dtype=torch.float64, device=x.device)
    P[0].fill_(1.0)
    dP[0].fill_(0.0)
    if n >= 1:
        P[1].copy_(x)
        dP[1].fill_(1.0)
    for k in range(2, n + 1):
        c1 = (2 * k - 1) / float(k)
        c2 = (k - 1) / float(k)
        P[k] = c1 * x * P[k - 1] - c2 * P[k - 2]
        dP[k] = c1 * (P[k - 1] + x * dP[k - 1]) - c2 * dP[k - 2]
    return P * sc, dP * sc


def legendre_eval2_t(n, x, sc):
    """Evaluate orthonormal P_k(x), P'_k(x), and exact P''_k(x) on GPU."""
    count = x.numel()
    P = torch.empty((n + 1, count), dtype=torch.float64, device=x.device)
    dP = torch.empty((n + 1, count), dtype=torch.float64, device=x.device)
    ddP = torch.empty((n + 1, count), dtype=torch.float64, device=x.device)
    P[0].fill_(1.0)
    dP[0].fill_(0.0)
    ddP[0].fill_(0.0)
    if n >= 1:
        P[1].copy_(x)
        dP[1].fill_(1.0)
        ddP[1].fill_(0.0)
    for k in range(2, n + 1):
        c1 = (2 * k - 1) / float(k)
        c2 = (k - 1) / float(k)
        P[k] = c1 * x * P[k - 1] - c2 * P[k - 2]
        dP[k] = c1 * (P[k - 1] + x * dP[k - 1]) - c2 * dP[k - 2]
        ddP[k] = c1 * (2.0 * dP[k - 1] + x * ddP[k - 1]) - c2 * ddP[k - 2]
    return P * sc, dP * sc, ddP * sc


class CubeTdBasisGPU:
    """Orthonormal Td-invariant polynomial basis on [-1, 1]^3 in PyTorch FP64."""

    def __init__(self, n, device):
        self.n = n
        self.device = device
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
        a_l = [t[0] for t in triples]
        b_l = [t[1] for t in triples]
        c_l = [t[2] for t in triples]
        self.a = torch.tensor(a_l, dtype=torch.long, device=device)
        self.b = torch.tensor(b_l, dtype=torch.long, device=device)
        self.c = torch.tensor(c_l, dtype=torch.long, device=device)
        self.sc1 = torch.tensor([t[3] for t in triples], dtype=torch.float64, device=device)
        self.sc = self.sc1.unsqueeze(1)
        self.rhs = torch.zeros(self.M, dtype=torch.float64, device=device)
        self.rhs[0] = 2.0 * math.sqrt(2.0)
        self.leg_sc = torch.sqrt(
            (2.0 * torch.arange(n + 1, dtype=torch.float64, device=device) + 1.0) / 2.0
        ).unsqueeze(1)
        z1 = torch.zeros(1, dtype=torch.float64, device=device)
        self.p0 = legendre_values_t(n, z1, self.leg_sc)[:, 0].contiguous()
        self.v_origin = (self.sc1 * (6.0 * self.p0[self.a] * self.p0[self.b] * self.p0[self.c])).contiguous()
        pairs = [
            (i, j)
            for i in range(n + 1)
            for j in range(n + 1 - i)
            if (i - j) % 2 == 0
        ]
        pmap = {p: idx for idx, p in enumerate(pairs)}
        self.pa = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
        self.pb = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
        self.p_ab = torch.tensor([pmap[(i, j)] for i, j in zip(a_l, b_l)], dtype=torch.long, device=device)
        self.p_ba = torch.tensor([pmap[(j, i)] for i, j in zip(a_l, b_l)], dtype=torch.long, device=device)
        self.p_bc = torch.tensor([pmap[(i, j)] for i, j in zip(b_l, c_l)], dtype=torch.long, device=device)
        self.p_cb = torch.tensor([pmap[(j, i)] for i, j in zip(b_l, c_l)], dtype=torch.long, device=device)
        self.p_ca = torch.tensor([pmap[(i, j)] for i, j in zip(c_l, a_l)], dtype=torch.long, device=device)
        self.p_ac = torch.tensor([pmap[(j, i)] for i, j in zip(c_l, a_l)], dtype=torch.long, device=device)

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
        if x.numel() == 0:
            return torch.zeros(self.M, dtype=torch.float64, device=self.device)
        Px = legendre_values_t(self.n, x, self.leg_sc)
        Py = legendre_values_t(self.n, y, self.leg_sc)
        Pz = legendre_values_t(self.n, z, self.leg_sc)
        XY = Px[self.pa] * Py[self.pb]
        T = XY @ (Pz * w24.unsqueeze(0)).T
        return self._sum6_T(T)

    def contract_gen_d2(self, Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz, w24, dx, dy, dz):
        pa = self.pa
        pb = self.pb
        Ax = ddPx * (dx * dx).unsqueeze(0)
        Bx = dPx * dx.unsqueeze(0)
        Ay = ddPy * (dy * dy).unsqueeze(0)
        By = dPy * dy.unsqueeze(0)
        Az = ddPz * (dz * dz).unsqueeze(0)
        Bz = dPz * dz.unsqueeze(0)
        S1 = Ax[pa] * Py[pb]
        S1.add_(Px[pa] * Ay[pb])
        S1.add_(Bx[pa] * By[pb], alpha=2.0)
        T = S1 @ (Pz * w24.unsqueeze(0)).T
        T.addmm_(Px[pa] * Py[pb], (Az * w24.unsqueeze(0)).T)
        S2 = Bx[pa] * Py[pb] + Px[pa] * By[pb]
        T.addmm_(S2, (Bz * (2.0 * w24).unsqueeze(0)).T)
        return self._sum6_T(T)

    def _gen_from_1d(self, Px, dPx, Py, dPy, Pz, dPz):
        a = self.a
        b = self.b
        c = self.c
        Pxa = Px[a]
        Pxb = Px[b]
        Pxc = Px[c]
        Pya = Py[a]
        Pyb = Py[b]
        Pyc = Py[c]
        Pza = Pz[a]
        Pzb = Pz[b]
        Pzc = Pz[c]
        dPxa = dPx[a]
        dPxb = dPx[b]
        dPxc = dPx[c]
        dPya = dPy[a]
        dPyb = dPy[b]
        dPyc = dPy[c]
        dPza = dPz[a]
        dPzb = dPz[b]
        dPzc = dPz[c]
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

    def eval_gen_grad(self, x, y, z):
        Px, dPx = legendre_eval1_t(self.n, x, self.leg_sc)
        Py, dPy = legendre_eval1_t(self.n, y, self.leg_sc)
        Pz, dPz = legendre_eval1_t(self.n, z, self.leg_sc)
        return self._gen_from_1d(Px, dPx, Py, dPy, Pz, dPz)

    def contract_plane(self, xa, zb, w12):
        if xa.numel() == 0:
            return torch.zeros(self.M, dtype=torch.float64, device=self.device)
        Pa = legendre_values_t(self.n, xa, self.leg_sc)
        Pb = legendre_values_t(self.n, zb, self.leg_sc)
        AA = Pa[self.pa] * Pa[self.pb]
        T = AA @ (Pb * (2.0 * w12).unsqueeze(0)).T
        return self.sc1 * (T[self.p_ab, self.c] + T[self.p_bc, self.a] + T[self.p_ca, self.b])

    def _plane_from_1d(self, Pa, dPa, Pb, dPb):
        a = self.a
        b = self.b
        c = self.c
        Paa = Pa[a]
        Pab = Pa[b]
        Pac = Pa[c]
        dPaa = dPa[a]
        dPab = dPa[b]
        dPac = dPa[c]
        Pba = Pb[a]
        Pbb = Pb[b]
        Pbc = Pb[c]
        dPba = dPb[a]
        dPbb = dPb[b]
        dPbc = dPb[c]
        sc2 = 2.0 * self.sc
        V = sc2 * (Paa * Pab * Pbc + Pab * Pac * Pba + Pac * Paa * Pbb)
        Va = sc2 * (
            (dPaa * Pab + Paa * dPab) * Pbc
            + (dPab * Pac + Pab * dPac) * Pba
            + (dPac * Paa + Pac * dPaa) * Pbb
        )
        Vb = sc2 * (Paa * Pab * dPbc + Pab * Pac * dPba + Pac * Paa * dPbb)
        return V, Va, Vb

    def eval_plane_grad(self, xa, zb):
        Pa, dPa = legendre_eval1_t(self.n, xa, self.leg_sc)
        Pb, dPb = legendre_eval1_t(self.n, zb, self.leg_sc)
        return self._plane_from_1d(Pa, dPa, Pb, dPb)

    def contract_plane_d2(self, Pa, dPa, ddPa, Pb, dPb, ddPb, w12, da, db):
        pa = self.pa
        pb = self.pb
        Aa = ddPa * (da * da).unsqueeze(0)
        Ba = dPa * da.unsqueeze(0)
        Ab = ddPb * (db * db).unsqueeze(0)
        Bb = dPb * db.unsqueeze(0)
        S1 = Aa[pa] * Pa[pb]
        S1.add_(Pa[pa] * Aa[pb])
        S1.add_(Ba[pa] * Ba[pb], alpha=2.0)
        T = S1 @ (Pb * (2.0 * w12).unsqueeze(0)).T
        T.addmm_(Pa[pa] * Pa[pb], (Ab * (2.0 * w12).unsqueeze(0)).T)
        S2 = Ba[pa] * Pa[pb] + Pa[pa] * Ba[pb]
        T.addmm_(S2, (Bb * (4.0 * w12).unsqueeze(0)).T)
        return self.sc1 * (T[self.p_ab, self.c] + T[self.p_bc, self.a] + T[self.p_ca, self.b])

    def eval_ax3_values(self, t):
        if t.numel() == 0:
            return torch.zeros((self.M, 0), dtype=torch.float64, device=self.device)
        Pt = legendre_values_t(self.n, t, self.leg_sc)
        return (6.0 * self.sc) * (Pt[self.a] * Pt[self.b] * Pt[self.c])

    def eval_ax3_grad(self, t):
        Pt, dPt = legendre_eval1_t(self.n, t, self.leg_sc)
        Pa = Pt[self.a]
        Pb = Pt[self.b]
        Pc = Pt[self.c]
        sc6 = 6.0 * self.sc
        V = sc6 * (Pa * Pb * Pc)
        Vt = sc6 * (dPt[self.a] * Pb * Pc + Pa * dPt[self.b] * Pc + Pa * Pb * dPt[self.c])
        return V, Vt

    def eval_ax3_jet(self, t):
        Pt, dPt, ddPt = legendre_eval2_t(self.n, t, self.leg_sc)
        Pa = Pt[self.a]
        Pb = Pt[self.b]
        Pc = Pt[self.c]
        dPa = dPt[self.a]
        dPb = dPt[self.b]
        dPc = dPt[self.c]
        sc6 = 6.0 * self.sc
        V = sc6 * (Pa * Pb * Pc)
        Vt = sc6 * (dPa * Pb * Pc + Pa * dPb * Pc + Pa * Pb * dPc)
        Vtt = sc6 * (
            ddPt[self.a] * Pb * Pc
            + Pa * ddPt[self.b] * Pc
            + Pa * Pb * ddPt[self.c]
            + 2.0 * (dPa * dPb * Pc + dPb * dPc * Pa + dPc * dPa * Pb)
        )
        return V, Vt, Vtt

    def eval_ax2_values(self, t):
        if t.numel() == 0:
            return torch.zeros((self.M, 0), dtype=torch.float64, device=self.device)
        Pt = legendre_values_t(self.n, t, self.leg_sc)
        p0 = self.p0.unsqueeze(1)
        a = self.a
        b = self.b
        c = self.c
        return (2.0 * self.sc) * (
            p0[a] * p0[b] * Pt[c] + p0[b] * p0[c] * Pt[a] + p0[c] * p0[a] * Pt[b]
        )

    def eval_ax2_grad(self, t):
        Pt, dPt = legendre_eval1_t(self.n, t, self.leg_sc)
        p0 = self.p0.unsqueeze(1)
        a = self.a
        b = self.b
        c = self.c
        sc2 = 2.0 * self.sc
        V = sc2 * (p0[a] * p0[b] * Pt[c] + p0[b] * p0[c] * Pt[a] + p0[c] * p0[a] * Pt[b])
        Vt = sc2 * (p0[a] * p0[b] * dPt[c] + p0[b] * p0[c] * dPt[a] + p0[c] * p0[a] * dPt[b])
        return V, Vt

    def eval_ax2_jet(self, t):
        Pt, dPt, ddPt = legendre_eval2_t(self.n, t, self.leg_sc)
        p0 = self.p0.unsqueeze(1)
        a = self.a
        b = self.b
        c = self.c
        sc2 = 2.0 * self.sc
        V = sc2 * (p0[a] * p0[b] * Pt[c] + p0[b] * p0[c] * Pt[a] + p0[c] * p0[a] * Pt[b])
        Vt = sc2 * (p0[a] * p0[b] * dPt[c] + p0[b] * p0[c] * dPt[a] + p0[c] * p0[a] * dPt[b])
        Vtt = sc2 * (p0[a] * p0[b] * ddPt[c] + p0[b] * p0[c] * ddPt[a] + p0[c] * p0[a] * ddPt[b])
        return V, Vt, Vtt


def _to_t(arr, device):
    return torch.as_tensor(np.asarray(arr, dtype=np.float64), dtype=torch.float64, device=device)


@torch.no_grad()
def varpro_weights_gpu(B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc, reg=1e-4):
    """GPU regularized least-squares initialization for Td orbit weights."""
    dev = B.device
    cols = []
    if xg.size:
        V, _, _, _ = B.eval_gen_grad(_to_t(xg, dev), _to_t(yg, dev), _to_t(zg, dev))
        cols.append(24.0 * V)
    if xa.size:
        V, _, _ = B.eval_plane_grad(_to_t(xa, dev), _to_t(zb, dev))
        cols.append(12.0 * V)
    if t4.size:
        cols.append(4.0 * B.eval_ax3_values(_to_t(t4, dev)))
    if t6.size:
        cols.append(6.0 * B.eval_ax2_values(_to_t(t6, dev)))
    if hc:
        cols.append(B.v_origin.unsqueeze(1))
    A = torch.cat(cols, dim=1)
    tail = np.array([wc]) if hc else np.array([])
    w0 = np.concatenate([wg, w12, w4, w6, tail])
    w0_t = _to_t(w0, dev)
    AtA = A.T @ A
    AtA.diagonal().add_(reg)
    rhs = A.T @ B.rhs + reg * w0_t
    L, info = torch.linalg.cholesky_ex(AtA, upper=False)
    if int(info.item()) == 0:
        w_vp = torch.cholesky_solve(rhs.unsqueeze(1), L, upper=False).squeeze(1)
    else:
        w_vp = torch.linalg.solve(AtA, rhs)
    w_vp = torch.maximum(w_vp, 0.1 * w0_t).cpu().numpy()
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


@torch.no_grad()
def solve_td_plain_gpu(
    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, has_centre, wc,
    steps=180, win=30, lam0=0.5, geo_tau=0.05, alpha=0.75, bold=2,
    xmax=1.12, pull_b=None, pull_wt=1.0,
):
    """GPU fold-free geodesic-accelerated Cholesky LM in plain (coords, v^2) variables."""
    dev = B.device
    ng = xg.size
    np_ = xa.size
    n4 = t4.size
    n6 = t6.size
    nc = 1 if has_centre else 0

    def pack_np(xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_):
        parts = [xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_]
        if nc:
            parts.append(np.array([vc_]))
        return np.concatenate(parts)

    def unpack_t(vec):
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
        vc_ = vec[o] if nc else None
        return xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_

    coord_idx_np = np.concatenate([
        np.arange(0, 3 * ng),
        np.arange(4 * ng, 4 * ng + 2 * np_),
        np.arange(4 * ng + 3 * np_, 4 * ng + 3 * np_ + n4),
        np.arange(4 * ng + 3 * np_ + 2 * n4, 4 * ng + 3 * np_ + 2 * n4 + n6),
    ]).astype(np.int64)
    coord_idx = torch.tensor(coord_idx_np, dtype=torch.long, device=dev)

    q = _to_t(
        pack_np(
            xg, yg, zg, np.sqrt(np.maximum(wg, 1e-16)),
            xa, zb, np.sqrt(np.maximum(w12, 1e-16)),
            t4, np.sqrt(np.maximum(w4, 1e-16)),
            t6, np.sqrt(np.maximum(w6, 1e-16)),
            math.sqrt(max(wc, 1e-16)) if nc else 0.0,
        ),
        dev,
    )
    U = q.numel()
    Jbuf = torch.empty((B.M, U), dtype=torch.float64, device=dev)

    def eval_res(vec):
        if coord_idx.numel() and float(torch.abs(vec[coord_idx]).max().item()) > xmax:
            return None
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack_t(vec)
        r = -B.rhs.clone()
        if ng:
            r = r + B.contract_gen(xg_, yg_, zg_, 24.0 * vg_ * vg_)
        if np_:
            r = r + B.contract_plane(xa_, zb_, 12.0 * v12_ * v12_)
        if n4:
            r = r + B.eval_ax3_values(t4_) @ (4.0 * v4_ * v4_)
        if n6:
            r = r + B.eval_ax2_values(t6_) @ (6.0 * v6_ * v6_)
        if nc:
            r = r + (vc_ * vc_) * B.v_origin
        return r

    def eval_res_jac_cache(vec):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack_t(vec)
        r = -B.rhs.clone()
        cache = {}
        o = 0
        if ng:
            Px, dPx, ddPx = legendre_eval2_t(B.n, xg_, B.leg_sc)
            Py, dPy, ddPy = legendre_eval2_t(B.n, yg_, B.leg_sc)
            Pz, dPz, ddPz = legendre_eval2_t(B.n, zg_, B.leg_sc)
            V, Vx, Vy, Vz = B._gen_from_1d(Px, dPx, Py, dPy, Pz, dPz)
            w24 = 24.0 * vg_ * vg_
            r = r + V @ w24
            Jbuf[:, o:o + ng] = Vx * w24.unsqueeze(0)
            o += ng
            Jbuf[:, o:o + ng] = Vy * w24.unsqueeze(0)
            o += ng
            Jbuf[:, o:o + ng] = Vz * w24.unsqueeze(0)
            o += ng
            Jbuf[:, o:o + ng] = V * (48.0 * vg_).unsqueeze(0)
            o += ng
            cache["g"] = (Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz, V, Vx, Vy, Vz, vg_, w24)
        if np_:
            Pa, dPa, ddPa = legendre_eval2_t(B.n, xa_, B.leg_sc)
            Pb, dPb, ddPb = legendre_eval2_t(B.n, zb_, B.leg_sc)
            V, Va, Vb = B._plane_from_1d(Pa, dPa, Pb, dPb)
            w12_ = 12.0 * v12_ * v12_
            r = r + V @ w12_
            Jbuf[:, o:o + np_] = Va * w12_.unsqueeze(0)
            o += np_
            Jbuf[:, o:o + np_] = Vb * w12_.unsqueeze(0)
            o += np_
            Jbuf[:, o:o + np_] = V * (24.0 * v12_).unsqueeze(0)
            o += np_
            cache["p"] = (Pa, dPa, ddPa, Pb, dPb, ddPb, V, Va, Vb, v12_, w12_)
        if n4:
            V, Vt, Vtt = B.eval_ax3_jet(t4_)
            w4_ = 4.0 * v4_ * v4_
            r = r + V @ w4_
            Jbuf[:, o:o + n4] = Vt * w4_.unsqueeze(0)
            o += n4
            Jbuf[:, o:o + n4] = V * (8.0 * v4_).unsqueeze(0)
            o += n4
            cache["4"] = (V, Vt, Vtt, v4_, w4_)
        if n6:
            V, Vt, Vtt = B.eval_ax2_jet(t6_)
            w6_ = 6.0 * v6_ * v6_
            r = r + V @ w6_
            Jbuf[:, o:o + n6] = Vt * w6_.unsqueeze(0)
            o += n6
            Jbuf[:, o:o + n6] = V * (12.0 * v6_).unsqueeze(0)
            o += n6
            cache["6"] = (V, Vt, Vtt, v6_, w6_)
        if nc:
            r = r + (vc_ * vc_) * B.v_origin
            Jbuf[:, o] = (2.0 * vc_) * B.v_origin
        return r, Jbuf, cache

    def eval_d2r(cache, v):
        dxg, dyg, dzg, dvg, dxa, dzb, dv12, dt4, dv4, dt6, dv6, dvc = unpack_t(v)
        d2 = torch.zeros(B.M, dtype=torch.float64, device=dev)
        if ng:
            Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz, V, Vx, Vy, Vz, vg_, w24 = cache["g"]
            d2 = d2 + B.contract_gen_d2(Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz, w24, dxg, dyg, dzg)
            c_w = 96.0 * vg_ * dvg
            d2 = d2 + Vx @ (c_w * dxg) + Vy @ (c_w * dyg) + Vz @ (c_w * dzg) + V @ (48.0 * dvg * dvg)
        if np_:
            Pa, dPa, ddPa, Pb, dPb, ddPb, V, Va, Vb, v12_, w12_ = cache["p"]
            d2 = d2 + B.contract_plane_d2(Pa, dPa, ddPa, Pb, dPb, ddPb, w12_, dxa, dzb)
            c_w = 48.0 * v12_ * dv12
            d2 = d2 + Va @ (c_w * dxa) + Vb @ (c_w * dzb) + V @ (24.0 * dv12 * dv12)
        if n4:
            V, Vt, Vtt, v4_, w4_ = cache["4"]
            d2 = d2 + Vtt @ (w4_ * dt4 * dt4) + Vt @ (16.0 * v4_ * dv4 * dt4) + V @ (8.0 * dv4 * dv4)
        if n6:
            V, Vt, Vtt, v6_, w6_ = cache["6"]
            d2 = d2 + Vtt @ (w6_ * dt6 * dt6) + Vt @ (24.0 * v6_ * dv6 * dt6) + V @ (12.0 * dv6 * dv6)
        if nc:
            d2 = d2 + (2.0 * dvc * dvc) * B.v_origin
        return d2

    def hinge_cost(vec):
        if pull_b is None or pull_wt <= 0.0:
            return 0.0
        xc = vec[coord_idx]
        ov = torch.clamp(torch.abs(xc) - pull_b, min=0.0)
        return 0.5 * pull_wt * float(torch.dot(ov, ov).item())

    r, J, cache = eval_res_jac_cache(q)
    r_init = float(torch.linalg.norm(r).item())
    c = 0.5 * float(torch.dot(r, r).item()) + hinge_cost(q)
    best_q = q.clone()
    best_c = c
    lam = lam0
    v_prev = None
    hist = [c]
    used = 0
    for it in range(steps):
        used = it + 1
        rn = float(torch.linalg.norm(r).item())
        if rn < 1e-13 and (pull_b is None or hinge_cost(q) < 1e-24):
            break
        H = J.T @ J
        g = J.T @ r
        if pull_b is not None and pull_wt > 0.0:
            xc = q[coord_idx]
            ov = torch.abs(xc) - pull_b
            act = ov > 0.0
            if bool(act.any().item()):
                ai = coord_idx[act]
                g[ai] = g[ai] + pull_wt * torch.sign(xc[act]) * ov[act]
                H[ai, ai] = H[ai, ai] + pull_wt
        diag = torch.clamp(H.diagonal(), min=1e-12)
        use_geo = (rn < geo_tau) if geo_tau > 0.0 else (geo_tau == 0.0)
        accepted = False
        for _ in range(10):
            H_d = H.clone()
            H_d.diagonal().add_(diag, alpha=lam)
            L, info = torch.linalg.cholesky_ex(H_d, upper=False)
            if int(info.item()) != 0:
                lam = min(1e8, lam * 5.0)
                continue
            v = torch.cholesky_solve((-g).unsqueeze(1), L, upper=False).squeeze(1)
            dq = v
            if use_geo:
                d2r = eval_d2r(cache, v)
                ga = J.T @ d2r
                a_vec = torch.cholesky_solve((-0.5 * ga).unsqueeze(1), L, upper=False).squeeze(1)
                nv = float(torch.linalg.norm(v).item())
                na = float(torch.linalg.norm(a_vec).item())
                if nv > 0.0 and na <= alpha * nv:
                    dq = v + a_vec
            q_try = q + dq
            r_try = eval_res(q_try)
            if r_try is None:
                lam = min(1e8, lam * 5.0)
                continue
            c_try = 0.5 * float(torch.dot(r_try, r_try).item()) + hinge_cost(q_try)
            ok = math.isfinite(c_try) and (c_try < c)
            if not ok and math.isfinite(c_try) and use_geo and bold > 0 and v_prev is not None:
                nv1 = float(torch.linalg.norm(v).item())
                nv0 = float(torch.linalg.norm(v_prev).item())
                if nv1 > 0.0 and nv0 > 0.0:
                    cosb = float(torch.dot(v, v_prev).item()) / (nv1 * nv0)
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
                    best_q = q.clone()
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

    rm = eval_res(best_q)
    res = float(torch.linalg.norm(rm).item()) if rm is not None else math.inf
    q_np = best_q.cpu().numpy()
    o = 0
    xg_ = q_np[o:o + ng]
    o += ng
    yg_ = q_np[o:o + ng]
    o += ng
    zg_ = q_np[o:o + ng]
    o += ng
    vg_ = q_np[o:o + ng]
    o += ng
    xa_ = q_np[o:o + np_]
    o += np_
    zb_ = q_np[o:o + np_]
    o += np_
    v12_ = q_np[o:o + np_]
    o += np_
    t4_ = q_np[o:o + n4]
    o += n4
    v4_ = q_np[o:o + n4]
    o += n4
    t6_ = q_np[o:o + n6]
    o += n6
    v6_ = q_np[o:o + n6]
    o += n6
    vc_ = float(q_np[o]) if nc else 0.0
    return (
        r_init, res, used,
        xg_, yg_, zg_, vg_ ** 2,
        xa_, zb_, v12_ ** 2,
        t4_, v4_ ** 2,
        t6_, v6_ ** 2,
        vc_ ** 2,
    )


@torch.no_grad()
def pull_td_manifold_gpu(
    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
    steps=60, margin=3e-4, target_bdist=5e-5, step_max=3e-3,
):
    """Slide an exact Td solution along ker(J) into (-1, 1)^3 on GPU."""
    dev = B.device
    ng = xg.size
    np_ = xa.size
    n4 = t4.size
    n6 = t6.size
    nc = int(hc)
    parts = [
        xg, yg, zg, np.sqrt(np.maximum(wg, 1e-16)),
        xa, zb, np.sqrt(np.maximum(w12, 1e-16)),
        t4, np.sqrt(np.maximum(w4, 1e-16)),
        t6, np.sqrt(np.maximum(w6, 1e-16)),
    ]
    if nc:
        parts.append(np.array([math.sqrt(max(wc, 1e-16))]))
    q = _to_t(np.concatenate(parts), dev)
    Jbuf = torch.empty((B.M, q.numel()), dtype=torch.float64, device=dev)

    def unpack_t(vec):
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
        vc_ = vec[o] if nc else None
        return xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_

    def eval_r(vec):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack_t(vec)
        r = -B.rhs.clone()
        if ng:
            r = r + B.contract_gen(xg_, yg_, zg_, 24.0 * vg_ * vg_)
        if np_:
            r = r + B.contract_plane(xa_, zb_, 12.0 * v12_ * v12_)
        if n4:
            r = r + B.eval_ax3_values(t4_) @ (4.0 * v4_ * v4_)
        if n6:
            r = r + B.eval_ax2_values(t6_) @ (6.0 * v6_ * v6_)
        if nc:
            r = r + (vc_ * vc_) * B.v_origin
        return r

    def eval_rJ(vec):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack_t(vec)
        r = -B.rhs.clone()
        o = 0
        if ng:
            V, Vx, Vy, Vz = B.eval_gen_grad(xg_, yg_, zg_)
            w24 = 24.0 * vg_ * vg_
            r = r + V @ w24
            Jbuf[:, o:o + ng] = Vx * w24.unsqueeze(0)
            o += ng
            Jbuf[:, o:o + ng] = Vy * w24.unsqueeze(0)
            o += ng
            Jbuf[:, o:o + ng] = Vz * w24.unsqueeze(0)
            o += ng
            Jbuf[:, o:o + ng] = V * (48.0 * vg_).unsqueeze(0)
            o += ng
        if np_:
            V, Va, Vb = B.eval_plane_grad(xa_, zb_)
            w12_ = 12.0 * v12_ * v12_
            r = r + V @ w12_
            Jbuf[:, o:o + np_] = Va * w12_.unsqueeze(0)
            o += np_
            Jbuf[:, o:o + np_] = Vb * w12_.unsqueeze(0)
            o += np_
            Jbuf[:, o:o + np_] = V * (24.0 * v12_).unsqueeze(0)
            o += np_
        if n4:
            V, Vt = B.eval_ax3_grad(t4_)
            w4_ = 4.0 * v4_ * v4_
            r = r + V @ w4_
            Jbuf[:, o:o + n4] = Vt * w4_.unsqueeze(0)
            o += n4
            Jbuf[:, o:o + n4] = V * (8.0 * v4_).unsqueeze(0)
            o += n4
        if n6:
            V, Vt = B.eval_ax2_grad(t6_)
            w6_ = 6.0 * v6_ * v6_
            r = r + V @ w6_
            Jbuf[:, o:o + n6] = Vt * w6_.unsqueeze(0)
            o += n6
            Jbuf[:, o:o + n6] = V * (12.0 * v6_).unsqueeze(0)
            o += n6
        if nc:
            r = r + (vc_ * vc_) * B.v_origin
            Jbuf[:, o] = (2.0 * vc_) * B.v_origin
        return r, Jbuf

    coord_slices = [
        (0, ng),
        (ng, 2 * ng),
        (2 * ng, 3 * ng),
        (4 * ng, 4 * ng + np_),
        (4 * ng + np_, 4 * ng + 2 * np_),
        (4 * ng + 3 * np_, 4 * ng + 3 * np_ + n4),
        (4 * ng + 3 * np_ + 2 * n4, 4 * ng + 3 * np_ + 2 * n4 + n6),
    ]
    coord_idx_np = np.concatenate([np.arange(lo, hi) for lo, hi in coord_slices if hi > lo]).astype(np.int64)
    coord_idx = torch.tensor(coord_idx_np, dtype=torch.long, device=dev)
    w_slices = [
        (3 * ng, 4 * ng),
        (4 * ng + 2 * np_, 4 * ng + 3 * np_),
        (4 * ng + 3 * np_ + n4, 4 * ng + 3 * np_ + 2 * n4),
        (4 * ng + 3 * np_ + 2 * n4 + n6, 4 * ng + 3 * np_ + 2 * n4 + 2 * n6),
    ]
    if nc:
        w_slices.append((q.numel() - 1, q.numel()))
    w_idx_np = np.concatenate([np.arange(lo, hi) for lo, hi in w_slices if hi > lo]).astype(np.int64)
    w_idx = torch.tensor(w_idx_np, dtype=torch.long, device=dev)

    def bounds_info(vec):
        mx = float(torch.abs(vec[coord_idx]).max().item()) if coord_idx.numel() else 0.0
        mv = float((vec[w_idx] ** 2).min().item()) if w_idx.numel() else 0.0
        return 1.0 - mx, mv

    b_tar = 1.0 - margin
    used = 0
    for _ in range(steps):
        used += 1
        r, J = eval_rJ(q)
        rn = float(torch.linalg.norm(r).item())
        bdist, min_w = bounds_info(q)
        if rn < 1e-13 and bdist >= target_bdist and min_w > 0.0:
            break
        G = J @ J.T
        G.diagonal().add_(1e-14)
        L, info = torch.linalg.cholesky_ex(G, upper=False)
        if int(info.item()) != 0:
            break
        dq_corr = J.T @ torch.cholesky_solve((-r).unsqueeze(1), L, upper=False).squeeze(1)
        if rn > 1e-6:
            alpha = 1.0
            for _ in range(8):
                q_try = q + alpha * dq_corr
                if float(torch.linalg.norm(eval_r(q_try)).item()) < rn:
                    q = q_try
                    break
                alpha *= 0.5
            continue
        max_abs = 1.0 - bdist
        g = torch.zeros_like(q)
        thresh = max(b_tar, max_abs - 5e-4)
        xc = q[coord_idx]
        ac = torch.abs(xc)
        mask = ac > thresh
        if bool(mask.any().item()):
            g[coord_idx[mask]] = -torch.sign(xc[mask]) * torch.exp(5e4 * (ac[mask] - max_abs))
        if float(torch.linalg.norm(g).item()) == 0.0:
            q = q + dq_corr
            continue
        d_null = g - J.T @ torch.cholesky_solve((J @ g).unsqueeze(1), L, upper=False).squeeze(1)
        max_d = float(torch.abs(d_null).max().item())
        if max_d < 1e-15:
            break
        best_q = None
        step_scale = step_max / max_d
        for factor in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
            q_try = q + dq_corr + (factor * step_scale) * d_null
            rn2 = float(torch.linalg.norm(eval_r(q_try)).item())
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
        rn = float(torch.linalg.norm(r).item())
        if rn < 1e-13:
            break
        G = J @ J.T
        G.diagonal().add_(1e-14)
        L, info = torch.linalg.cholesky_ex(G, upper=False)
        if int(info.item()) != 0:
            break
        q = q + J.T @ torch.cholesky_solve((-r).unsqueeze(1), L, upper=False).squeeze(1)

    rn = float(torch.linalg.norm(eval_r(q)).item())
    q_np = q.cpu().numpy()
    o = 0
    xg_ = q_np[o:o + ng]
    o += ng
    yg_ = q_np[o:o + ng]
    o += ng
    zg_ = q_np[o:o + ng]
    o += ng
    vg_ = q_np[o:o + ng]
    o += ng
    xa_ = q_np[o:o + np_]
    o += np_
    zb_ = q_np[o:o + np_]
    o += np_
    v12_ = q_np[o:o + np_]
    o += np_
    t4_ = q_np[o:o + n4]
    o += n4
    v4_ = q_np[o:o + n4]
    o += n4
    t6_ = q_np[o:o + n6]
    o += n6
    v6_ = q_np[o:o + n6]
    o += n6
    vc_ = float(q_np[o]) if nc else 0.0
    return (
        rn, used,
        xg_, yg_, zg_, vg_ ** 2,
        xa_, zb_, v12_ ** 2,
        t4_, v4_ ** 2,
        t6_, v6_ ** 2,
        vc_ ** 2,
    )


@torch.no_grad()
def _td_cholesky_gram(J):
    """Cholesky factor of G = J @ J.T with adaptive diagonal jitter."""
    G = J @ J.T
    diag = G.diagonal()
    for jitter in (1e-14, 1e-12, 1e-10, 1e-8):
        G_try = G.clone()
        G_try.diagonal().add_(jitter)
        L, info = torch.linalg.cholesky_ex(G_try, upper=False)
        if int(info.item()) == 0:
            return L
    return None


@torch.no_grad()
def pull_td_nullspace_gpu(
    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
    steps=80, target_bdist=2e-4, fraction=0.5, tau_factor=0.1, tol=1e-12,
):
    """Walk along ker(J) using adaptive-tau boundary barrier + Gauss-Newton polish on GPU."""
    dev = B.device
    ng = xg.size
    np_ = xa.size
    n4 = t4.size
    n6 = t6.size
    nc = int(hc)
    parts = [
        xg, yg, zg, np.sqrt(np.maximum(wg, 1e-16)),
        xa, zb, np.sqrt(np.maximum(w12, 1e-16)),
        t4, np.sqrt(np.maximum(w4, 1e-16)),
        t6, np.sqrt(np.maximum(w6, 1e-16)),
    ]
    if nc:
        parts.append(np.array([math.sqrt(max(wc, 1e-16))]))
    q = _to_t(np.concatenate(parts), dev)
    Jbuf = torch.empty((B.M, q.numel()), dtype=torch.float64, device=dev)

    def unpack_t(vec):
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
        vc_ = vec[o] if nc else None
        return xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_

    def eval_r(vec):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack_t(vec)
        r = -B.rhs.clone()
        if ng:
            r = r + B.contract_gen(xg_, yg_, zg_, 24.0 * vg_ * vg_)
        if np_:
            r = r + B.contract_plane(xa_, zb_, 12.0 * v12_ * v12_)
        if n4:
            r = r + B.eval_ax3_values(t4_) @ (4.0 * v4_ * v4_)
        if n6:
            r = r + B.eval_ax2_values(t6_) @ (6.0 * v6_ * v6_)
        if nc:
            r = r + (vc_ * vc_) * B.v_origin
        return r

    def eval_rJ(vec):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack_t(vec)
        r = -B.rhs.clone()
        o = 0
        if ng:
            V, Vx, Vy, Vz = B.eval_gen_grad(xg_, yg_, zg_)
            w24 = 24.0 * vg_ * vg_
            r = r + V @ w24
            Jbuf[:, o:o + ng] = Vx * w24.unsqueeze(0)
            o += ng
            Jbuf[:, o:o + ng] = Vy * w24.unsqueeze(0)
            o += ng
            Jbuf[:, o:o + ng] = Vz * w24.unsqueeze(0)
            o += ng
            Jbuf[:, o:o + ng] = V * (48.0 * vg_).unsqueeze(0)
            o += ng
        if np_:
            V, Va, Vb = B.eval_plane_grad(xa_, zb_)
            w12_ = 12.0 * v12_ * v12_
            r = r + V @ w12_
            Jbuf[:, o:o + np_] = Va * w12_.unsqueeze(0)
            o += np_
            Jbuf[:, o:o + np_] = Vb * w12_.unsqueeze(0)
            o += np_
            Jbuf[:, o:o + np_] = V * (24.0 * v12_).unsqueeze(0)
            o += np_
        if n4:
            V, Vt = B.eval_ax3_grad(t4_)
            w4_ = 4.0 * v4_ * v4_
            r = r + V @ w4_
            Jbuf[:, o:o + n4] = Vt * w4_.unsqueeze(0)
            o += n4
            Jbuf[:, o:o + n4] = V * (8.0 * v4_).unsqueeze(0)
            o += n4
        if n6:
            V, Vt = B.eval_ax2_grad(t6_)
            w6_ = 6.0 * v6_ * v6_
            r = r + V @ w6_
            Jbuf[:, o:o + n6] = Vt * w6_.unsqueeze(0)
            o += n6
            Jbuf[:, o:o + n6] = V * (12.0 * v6_).unsqueeze(0)
            o += n6
        if nc:
            r = r + (vc_ * vc_) * B.v_origin
            Jbuf[:, o] = (2.0 * vc_) * B.v_origin
        return r, Jbuf

    coord_specs = [
        (0, ng, 24.0),
        (ng, 2 * ng, 24.0),
        (2 * ng, 3 * ng, 24.0),
        (4 * ng, 4 * ng + np_, 24.0),
        (4 * ng + np_, 4 * ng + 2 * np_, 12.0),
        (4 * ng + 3 * np_, 4 * ng + 3 * np_ + n4, 12.0),
        (4 * ng + 3 * np_ + 2 * n4, 4 * ng + 3 * np_ + 2 * n4 + n6, 6.0),
    ]
    coord_idx_list = []
    coord_mult_list = []
    for lo, hi, mult in coord_specs:
        if hi > lo:
            coord_idx_list.append(np.arange(lo, hi, dtype=np.int64))
            coord_mult_list.append(np.full(hi - lo, mult, dtype=np.float64))
    coord_idx = torch.tensor(np.concatenate(coord_idx_list), dtype=torch.long, device=dev)
    coord_mult = torch.tensor(np.concatenate(coord_mult_list), dtype=torch.float64, device=dev)

    w_slices = [
        (3 * ng, 4 * ng),
        (4 * ng + 2 * np_, 4 * ng + 3 * np_),
        (4 * ng + 3 * np_ + n4, 4 * ng + 3 * np_ + 2 * n4),
        (4 * ng + 3 * np_ + 2 * n4 + n6, 4 * ng + 3 * np_ + 2 * n4 + 2 * n6),
    ]
    if nc:
        w_slices.append((q.numel() - 1, q.numel()))
    w_idx = torch.tensor(
        np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in w_slices if hi > lo]),
        dtype=torch.long,
        device=dev,
    )

    def bounds_info(vec):
        mx = float(torch.abs(vec[coord_idx]).max().item()) if coord_idx.numel() else 0.0
        mv = float((vec[w_idx] ** 2).min().item()) if w_idx.numel() else 0.0
        return 1.0 - mx, mv

    def polish_gn(vec, max_iters=15):
        cur = vec
        rn_cur = float(torch.linalg.norm(eval_r(cur)).item())
        for _ in range(max_iters):
            if rn_cur < 1e-13:
                break
            r_c, J_c = eval_rJ(cur)
            L_c = _td_cholesky_gram(J_c)
            if L_c is None:
                break
            dq = J_c.T @ torch.cholesky_solve((-r_c).unsqueeze(1), L_c, upper=False).squeeze(1)
            alpha = 1.0
            improved = False
            for _ in range(8):
                cand = cur + alpha * dq
                rn_try = float(torch.linalg.norm(eval_r(cand)).item())
                if math.isfinite(rn_try) and rn_try < rn_cur:
                    cur = cand
                    rn_cur = rn_try
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                break
        return rn_cur, cur

    frac = fraction
    used = 0
    for step_idx in range(steps):
        used += 1
        r, J = eval_rJ(q)
        rn = float(torch.linalg.norm(r).item())
        bdist, min_w = bounds_info(q)
        if step_idx == 0 or step_idx % 10 == 0 or (rn < 1e-13 and bdist >= target_bdist):
            print(f"  pull_ns step={step_idx} res={rn:.2e} bdist={bdist:+.2e} min_w={min_w:.2e} frac={frac:.2e}", flush=True)
        if rn < 1e-13 and bdist >= target_bdist and min_w > 0.0:
            break
        if rn > 1e-10:
            rn, q = polish_gn(q, max_iters=12)
            r, J = eval_rJ(q)
            bdist, min_w = bounds_info(q)
        L = _td_cholesky_gram(J)
        if L is None:
            break
        xc = q[coord_idx]
        ac = torch.abs(xc)
        max_abs = float(ac.max().item())
        tau = tau_factor * max(abs(bdist), 1e-5)
        grad = torch.zeros_like(q)
        ex = torch.exp(torch.clamp((ac - max_abs) / tau, min=-80.0))
        grad[coord_idx] = coord_mult * torch.sign(xc) * ex
        d_null = -(grad - J.T @ torch.cholesky_solve((J @ grad).unsqueeze(1), L, upper=False).squeeze(1))
        largest = float(torch.abs(d_null[coord_idx]).max().item())
        if not (largest > 0.0):
            break
        step_ref = max(abs(bdist), 5e-4)
        accepted = False
        f_try = frac
        for _ in range(10):
            alpha = f_try * step_ref / largest
            cand = q + alpha * d_null
            rn2, pol = polish_gn(cand, max_iters=15)
            bd2, mw2 = bounds_info(pol)
            if rn2 < tol and bd2 > bdist + 1e-9 and mw2 > 0.0:
                if bdist > 0.0 and bd2 <= 0.0:
                    f_try *= 0.5
                    continue
                q = pol
                frac = min(2.0 * f_try, 8.0 * fraction)
                accepted = True
                break
            f_try *= 0.5
        if not accepted:
            break

    rn, q = polish_gn(q, max_iters=8)
    q_np = q.cpu().numpy()
    o = 0
    xg_ = q_np[o:o + ng]
    o += ng
    yg_ = q_np[o:o + ng]
    o += ng
    zg_ = q_np[o:o + ng]
    o += ng
    vg_ = q_np[o:o + ng]
    o += ng
    xa_ = q_np[o:o + np_]
    o += np_
    zb_ = q_np[o:o + np_]
    o += np_
    v12_ = q_np[o:o + np_]
    o += np_
    t4_ = q_np[o:o + n4]
    o += n4
    v4_ = q_np[o:o + n4]
    o += n4
    t6_ = q_np[o:o + n6]
    o += n6
    v6_ = q_np[o:o + n6]
    o += n6
    vc_ = float(q_np[o]) if nc else 0.0
    return (
        rn, used,
        xg_, yg_, zg_, vg_ ** 2,
        xa_, zb_, v12_ ** 2,
        t4_, v4_ ** 2,
        t6_, v6_ ** 2,
        vc_ ** 2,
    )


@torch.no_grad()
def prune_td_orbits_gpu(
    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc, target_n
):
    """Eliminate generic 24-orbits along ker(J) on GPU until N <= target_n."""
    dev = B.device
    ng = xg.size
    np_ = xa.size
    n4 = t4.size
    n6 = t6.size
    nc = int(hc)

    def pack_np(xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_):
        parts = [xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_]
        if nc:
            parts.append(np.array([vc_]))
        return np.concatenate(parts)

    def unpack_t(vec, cur_ng):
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
        vc_ = vec[o] if nc else None
        return xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_

    def eval_r(vec, cur_ng):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack_t(vec, cur_ng)
        r = -B.rhs.clone()
        if cur_ng:
            r = r + B.contract_gen(xg_, yg_, zg_, 24.0 * vg_ * vg_)
        if np_:
            r = r + B.contract_plane(xa_, zb_, 12.0 * v12_ * v12_)
        if n4:
            r = r + B.eval_ax3_values(t4_) @ (4.0 * v4_ * v4_)
        if n6:
            r = r + B.eval_ax2_values(t6_) @ (6.0 * v6_ * v6_)
        if nc:
            r = r + (vc_ * vc_) * B.v_origin
        return r

    def eval_rJ(vec, cur_ng):
        xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack_t(vec, cur_ng)
        J = torch.empty((B.M, vec.numel()), dtype=torch.float64, device=dev)
        r = -B.rhs.clone()
        o = 0
        if cur_ng:
            V, Vx, Vy, Vz = B.eval_gen_grad(xg_, yg_, zg_)
            w24 = 24.0 * vg_ * vg_
            r = r + V @ w24
            J[:, o:o + cur_ng] = Vx * w24.unsqueeze(0)
            o += cur_ng
            J[:, o:o + cur_ng] = Vy * w24.unsqueeze(0)
            o += cur_ng
            J[:, o:o + cur_ng] = Vz * w24.unsqueeze(0)
            o += cur_ng
            J[:, o:o + cur_ng] = V * (48.0 * vg_).unsqueeze(0)
            o += cur_ng
        if np_:
            V, Va, Vb = B.eval_plane_grad(xa_, zb_)
            w12_ = 12.0 * v12_ * v12_
            r = r + V @ w12_
            J[:, o:o + np_] = Va * w12_.unsqueeze(0)
            o += np_
            J[:, o:o + np_] = Vb * w12_.unsqueeze(0)
            o += np_
            J[:, o:o + np_] = V * (24.0 * v12_).unsqueeze(0)
            o += np_
        if n4:
            V, Vt = B.eval_ax3_grad(t4_)
            w4_ = 4.0 * v4_ * v4_
            r = r + V @ w4_
            J[:, o:o + n4] = Vt * w4_.unsqueeze(0)
            o += n4
            J[:, o:o + n4] = V * (8.0 * v4_).unsqueeze(0)
            o += n4
        if n6:
            V, Vt = B.eval_ax2_grad(t6_)
            w6_ = 6.0 * v6_ * v6_
            r = r + V @ w6_
            J[:, o:o + n6] = Vt * w6_.unsqueeze(0)
            o += n6
            J[:, o:o + n6] = V * (12.0 * v6_).unsqueeze(0)
            o += n6
        if nc:
            r = r + (vc_ * vc_) * B.v_origin
            J[:, o] = (2.0 * vc_) * B.v_origin
        return r, J

    q = _to_t(
        pack_np(
            xg, yg, zg, np.sqrt(np.maximum(wg, 1e-16)),
            xa, zb, np.sqrt(np.maximum(w12, 1e-16)),
            t4, np.sqrt(np.maximum(w4, 1e-16)),
            t6, np.sqrt(np.maximum(w6, 1e-16)),
            math.sqrt(max(wc, 1e-16)) if nc else 0.0,
        ),
        dev,
    )
    N = 24 * ng + 12 * np_ + 4 * n4 + 6 * n6 + nc
    while N > target_n and q.numel() - 4 > B.M and ng > 0:
        _, J = eval_rJ(q, ng)
        L = _td_cholesky_gram(J)
        if L is None:
            break
        vg = q[3 * ng:4 * ng]
        k_cand = min(40, ng)
        cand = torch.argsort(torch.abs(vg))[:k_cand]
        cols = 3 * ng + cand
        E = J[:, cols]
        sol = torch.cholesky_solve(E, L, upper=False)
        projs = (E * sol).sum(dim=0)
        null_fracs = torch.clamp(1.0 - projs, min=0.0)
        scores = null_fracs / (torch.abs(vg[cand]) + 1e-12)
        order = torch.argsort(scores, descending=True).cpu().tolist()
        cand_list = cand.cpu().tolist()

        pruned = False
        for pos in order[:6]:
            idx = int(cand_list[pos])
            q_work = q.clone()
            col = 3 * ng + idx
            ok = True
            for _ in range(50):
                v_cur = float(q_work[col].item())
                if abs(v_cur) < 1e-3:
                    break
                r_w, J_w = eval_rJ(q_work, ng)
                rn = float(torch.linalg.norm(r_w).item())
                L_w = _td_cholesky_gram(J_w)
                if L_w is None:
                    ok = False
                    break
                dq_corr = J_w.T @ torch.cholesky_solve((-r_w).unsqueeze(1), L_w, upper=False).squeeze(1)
                if rn > 1e-6:
                    q_work = q_work + dq_corr
                    continue
                sgn = 1.0 if v_cur >= 0.0 else -1.0
                g = torch.zeros_like(q_work)
                g[col] = -sgn
                d_null = g - J_w.T @ torch.cholesky_solve((-sgn * J_w[:, col]).unsqueeze(1), L_w, upper=False).squeeze(1)
                dv = float(d_null[col].item())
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
                    if float(torch.abs(q_try[:3 * ng]).max().item()) > 1.2:
                        continue
                    rn2 = float(torch.linalg.norm(eval_r(q_try, ng)).item())
                    if rn2 < 5e-3 and abs(float(q_try[col].item())) < abs(v_cur):
                        q_work = q_try
                        accepted = True
                        break
                if not accepted:
                    ok = False
                    break
            if not ok or abs(float(q_work[col].item())) > 2e-3:
                continue
            xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_ = unpack_t(q_work, ng)
            keep = torch.ones(ng, dtype=torch.bool, device=dev)
            keep[idx] = False
            ng_new = ng - 1
            parts_new = [
                xg_[keep], yg_[keep], zg_[keep], vg_[keep],
                xa_, zb_, v12_, t4_, v4_, t6_, v6_,
            ]
            if nc:
                parts_new.append(vc_.unsqueeze(0))
            q_new = torch.cat(parts_new)
            rn_new = 1.0
            for _ in range(6):
                r_n, J_n = eval_rJ(q_new, ng_new)
                rn_new = float(torch.linalg.norm(r_n).item())
                if rn_new < 1e-13:
                    break
                L_n = _td_cholesky_gram(J_n)
                if L_n is None:
                    break
                dq_n = J_n.T @ torch.cholesky_solve((-r_n).unsqueeze(1), L_n, upper=False).squeeze(1)
                alpha = 1.0
                for _ in range(8):
                    q_try = q_new + alpha * dq_n
                    rn2 = float(torch.linalg.norm(eval_r(q_try, ng_new)).item())
                    if rn2 < rn_new:
                        q_new = q_try
                        rn_new = rn2
                        break
                    alpha *= 0.5
            if rn_new <= 1e-11:
                q = q_new
                ng = ng_new
                N = 24 * ng + 12 * np_ + 4 * n4 + 6 * n6 + nc
                print(f"  pruned orbit -> N={N} (k24={ng}) res={rn_new:.2e}", flush=True)
                pruned = True
                break
        if not pruned:
            break

    rn = float(torch.linalg.norm(eval_r(q, ng)).item())
    q_np = q.cpu().numpy()
    o = 0
    xg_ = q_np[o:o + ng]
    o += ng
    yg_ = q_np[o:o + ng]
    o += ng
    zg_ = q_np[o:o + ng]
    o += ng
    vg_ = q_np[o:o + ng]
    o += ng
    xa_ = q_np[o:o + np_]
    o += np_
    zb_ = q_np[o:o + np_]
    o += np_
    v12_ = q_np[o:o + np_]
    o += np_
    t4_ = q_np[o:o + n4]
    o += n4
    v4_ = q_np[o:o + n4]
    o += n4
    t6_ = q_np[o:o + n6]
    o += n6
    v6_ = q_np[o:o + n6]
    o += n6
    vc_ = float(q_np[o]) if nc else 0.0
    return (
        rn,
        xg_, yg_, zg_, vg_ ** 2,
        xa_, zb_, v12_ ** 2,
        t4_, v4_ ** 2,
        t6_, v6_ ** 2,
        vc_ ** 2,
    )


@torch.no_grad()
def pull_td_move_gpu(
    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
    margin=2e-4, penalty_weights=(10.0, 100.0, 1000.0),
):
    """Radially project outer Td coordinates onto 1 - margin, then run penalized + polished GPU LM."""
    limit = 1.0 - margin

    def clip_arr(arr):
        a = arr.copy()
        if a.size:
            mask = np.abs(a) > limit
            a[mask] = np.sign(a[mask]) * limit
        return a

    xg0 = clip_arr(xg)
    yg0 = clip_arr(yg)
    zg0 = clip_arr(zg)
    xa0 = clip_arr(xa)
    zb0 = clip_arr(zb)
    t40 = clip_arr(t4)
    t60 = clip_arr(t6)

    for pw in penalty_weights:
        _, res1, it1, xg1, yg1, zg1, wg1, xa1, zb1, w121, t41, w41, t61, w61, wc1 = solve_td_plain_gpu(
            B, xg0, yg0, zg0, wg, xa0, zb0, w12, t40, w4, t60, w6, hc, wc,
            steps=100, win=30, lam0=1e-4, geo_tau=-1.0,
            pull_b=limit, pull_wt=pw,
        )
        nodes1, _ = expand_td(xg1, yg1, zg1, wg1, xa1, zb1, w121, t41, w41, t61, w61, hc, wc1)
        bd1 = float(1.0 - np.abs(nodes1).max())
        if bd1 <= 0.0:
            print(f"  pull_move pw={pw:g}: stage1 res={res1:.2e} bdist={bd1:+.2e} (still outside)", flush=True)
            continue
        _, res2, it2, xg2, yg2, zg2, wg2, xa2, zb2, w122, t42, w42, t62, w62, wc2 = solve_td_plain_gpu(
            B, xg1, yg1, zg1, wg1, xa1, zb1, w121, t41, w41, t61, w61, hc, wc1,
            steps=80, win=25, lam0=1e-5, geo_tau=0.05, xmax=1.0 - 1e-8,
        )
        nodes, weights = expand_td(xg2, yg2, zg2, wg2, xa2, zb2, w122, t42, w42, t62, w62, hc, wc2)
        bd = float(1.0 - np.abs(nodes).max())
        mw = float(weights.min())
        print(f"  pull_move pw={pw:g}: res={res2:.2e} bdist={bd:+.2e} min_w={mw:.2e}", flush=True)
        if res2 < 1e-12 and bd > 0.0 and mw > 0.0:
            return res2, it1 + it2, xg2, yg2, zg2, wg2, xa2, zb2, w122, t42, w42, t62, w62, wc2
    return None


def parse_floats(s):
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def parse_ints(s):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def run_one(B, a, extra_unk, pnorm, r0, eps, shift):
    """Run one Td configuration on GPU and return (ok, info)."""
    t0 = time.time()
    (
        _B_cpu, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc, _
    ) = bcc_td_start(a.degree, extra_unk, pnorm, r0, eps, shift)
    if a.varpro:
        wg, w12, w4, w6, wc = varpro_weights_gpu(
            B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc
        )
    U = 4 * xg.size + 3 * xa.size + 2 * t4.size + 2 * t6.size + int(hc)
    r0_val, res, used, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = solve_td_plain_gpu(
        B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
        steps=a.steps, win=a.win, lam0=a.lam0, geo_tau=a.geo_tau,
    )
    if res < 1e-11:
        nodes0, weights0 = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
        print(
            f"  LM solved deg={a.degree} N={len(nodes0)} res={res:.2e} "
            f"bdist={1.0 - float(np.abs(nodes0).max()):+.2e} min_w={float(weights0.min()):.2e} "
            f"it={used} ({time.time() - t0:.1f}s)",
            flush=True,
        )
    nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
    mx = float(np.abs(nodes).max())
    if res < 1e-11 and mx >= 1.0 - a.pull_margin and a.pull_steps > 0:
        if a.pull_mode == "nullspace":
            res, it2, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = pull_td_nullspace_gpu(
                B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                steps=a.pull_steps, target_bdist=a.target_bdist,
            )
            used += it2
            nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
            if float(1.0 - np.abs(nodes).max()) <= 0.0:
                mv = pull_td_move_gpu(
                    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                    margin=a.target_bdist,
                )
                if mv is not None:
                    res, it3, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = mv
                    used += it3
                    nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
        elif a.pull_mode == "manifold":
            res, it2, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = pull_td_manifold_gpu(
                B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                steps=a.pull_steps, margin=a.pull_margin, target_bdist=a.target_bdist,
            )
            used += it2
            nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
        else:
            _, res, it2, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = solve_td_plain_gpu(
                B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                steps=a.pull_steps, win=a.win, lam0=1e-3, geo_tau=0.0,
                pull_b=1.0 - a.pull_margin, pull_wt=2.0,
            )
            used += it2
            nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
            mx = float(np.abs(nodes).max())
            if mx < 1.0 - 1e-7:
                _, res, it3, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = solve_td_plain_gpu(
                    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                    steps=50, win=20, lam0=1e-1, geo_tau=0.0, xmax=1.0 - 1e-8,
                )
                used += it3
                nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
    if a.prune_below_z and res < 1e-11:
        z_bound = math.ceil(math.comb(a.degree + 3, 3) / 4)
        prune_target = a.prune_target if a.prune_target > 0 else (z_bound - 10)
        res, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = prune_td_orbits_gpu(
            B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
            target_n=prune_target,
        )
        nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
        if res < 1e-11 and float(1.0 - np.abs(nodes).max()) < a.target_bdist and a.pull_steps > 0:
            res, it4, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = pull_td_nullspace_gpu(
                B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                steps=a.pull_steps, target_bdist=a.target_bdist,
            )
            used += it4
            nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
            if float(1.0 - np.abs(nodes).max()) <= 0.0:
                mv = pull_td_move_gpu(
                    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                    margin=a.target_bdist,
                )
                if mv is not None:
                    res, it5, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = mv
                    used += it5
                    nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
    bdist = float(1.0 - np.abs(nodes).max())
    min_w = float(weights.min())
    dt = time.time() - t0
    U_final = 4 * xg.size + 3 * xa.size + 2 * t4.size + 2 * t6.size + int(hc)
    print(
        f"Td_gpu deg={a.degree} N={len(nodes)} (k24={xg.size} k12={xa.size} k4={t4.size} k6={t6.size} "
        f"c={int(hc)} U={U_final}/{B.M}) extra={extra_unk} eps={eps} r0={r0} p={pnorm} sh={shift}: "
        f"init={r0_val:.2e} -> res={res:.2e} bdist={bdist:+.2e} min_w={min_w:.2e} it={used} ({dt:.1f}s)",
        flush=True,
    )
    ok = (res < 1e-12 and min_w > 0.0 and (bdist > 0.0 or a.write_po))
    return ok, {
        "nodes": nodes,
        "weights": weights,
        "N": len(nodes),
        "extra_unk": extra_unk,
        "pnorm": pnorm,
        "r0": r0,
        "eps": eps,
        "shift": shift,
        "res": res,
        "bdist": bdist,
        "min_w": min_w,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--extra-unk", type=int, default=20)
    ap.add_argument("--extra-unk-list", type=str, default="")
    ap.add_argument("--pnorm", type=float, default=12.0)
    ap.add_argument("--pnorms", type=str, default="")
    ap.add_argument("--r0", type=float, default=0.35)
    ap.add_argument("--r0s", type=str, default="")
    ap.add_argument("--eps", type=float, default=-0.0092)
    ap.add_argument("--eps-list", type=str, default="")
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--win", type=int, default=35)
    ap.add_argument("--lam0", type=float, default=0.5)
    ap.add_argument("--geo-tau", type=float, default=0.05)
    ap.add_argument("--pull-margin", type=float, default=5e-4)
    ap.add_argument("--target-bdist", type=float, default=2e-4)
    ap.add_argument("--pull-steps", type=int, default=80)
    ap.add_argument("--pull-mode", choices=("nullspace", "manifold", "hinge"), default="nullspace")
    ap.add_argument("--prune-below-z", action="store_true")
    ap.add_argument("--prune-target", type=int, default=0)
    ap.add_argument("--varpro", action="store_true")
    ap.add_argument("--write-po", action="store_true")
    ap.add_argument("--stop-any", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = resolve_device(a.device)
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    B = CubeTdBasisGPU(a.degree, device)
    print(f"CubeTdBasisGPU deg={a.degree} M_Td={B.M} device={dev_name}", flush=True)

    extras = parse_ints(a.extra_unk_list) if a.extra_unk_list else [a.extra_unk]
    pnorms = parse_floats(a.pnorms) if a.pnorms else [a.pnorm]
    r0s = parse_floats(a.r0s) if a.r0s else [a.r0]
    epss = parse_floats(a.eps_list) if a.eps_list else [a.eps]

    best = None
    for extra_unk in extras:
        for pnorm in pnorms:
            for eps in epss:
                for r0 in r0s:
                    ok, info = run_one(B, a, extra_unk, pnorm, r0, eps, a.shift)
                    if not ok:
                        continue
                    is_pi = info["bdist"] > 0.0
                    better = best is None
                    if not better:
                        best_pi = best["bdist"] > 0.0
                        if is_pi and not best_pi:
                            better = True
                        elif is_pi == best_pi and info["N"] < best["N"]:
                            better = True
                    if better:
                        best = info
                        quality = "PI" if is_pi else "PO"
                        out_path = a.out.replace("{N}", str(info["N"]))
                        args_rep = [
                            "--degree", str(a.degree),
                            "--extra-unk", str(extra_unk),
                            "--pnorm", f"{pnorm:.17g}",
                            "--r0", f"{r0:.17g}",
                            "--eps", f"{eps:.17g}",
                            "--steps", str(a.steps),
                            "--win", str(a.win),
                            "--lam0", f"{a.lam0:.17g}",
                            "--geo-tau", f"{a.geo_tau:.17g}",
                            "--pull-margin", f"{a.pull_margin:.17g}",
                            "--target-bdist", f"{a.target_bdist:.17g}",
                            "--pull-steps", str(a.pull_steps),
                            "--pull-mode", a.pull_mode,
                        ]
                        if a.shift != 0.0:
                            args_rep.extend(["--shift", f"{a.shift:.17g}"])
                        if a.prune_below_z:
                            args_rep.append("--prune-below-z")
                        if a.prune_target > 0:
                            args_rep.extend(["--prune-target", str(a.prune_target)])
                        if a.varpro:
                            args_rep.append("--varpro")
                        if a.write_po and not is_pi:
                            args_rep.append("--write-po")
                        args_rep.extend(["--out", out_path])
                        cmd = "python code_gpu/cube_cheb_td_gpu.py " + shlex.join(args_rep)
                        rule = {
                            "id": f"CA-C3-{a.degree:02d}-{info['N']}-{quality}-MPC",
                            "family": f"minimal_pointcount_for_degree_n_{quality}",
                            "domain": "cube",
                            "dimension": 3,
                            "degree": a.degree,
                            "points": info["N"],
                            "quality": quality,
                            "symmetry": "demi",
                            "origin": "found",
                            "method": (
                                f"Deterministic Td-symmetric BCC Chebyshev lattice start "
                                f"(extra_unk={extra_unk}, eps={eps:.17g}, r0={r0:.17g}, pnorm={pnorm:.17g}) "
                                f"solved on GPU FP64 with fold-free geodesic-accelerated Cholesky LM"
                            ),
                            "author": "Antigravity (AI-assisted)",
                            "reproduce": {
                                "script": "code_gpu/cube_cheb_td_gpu.py",
                                "seed": 0,
                                "command": cmd,
                            },
                            "status": "numerical",
                            "residual_reported": info["res"],
                            "nodes": info["nodes"].tolist(),
                            "weights": info["weights"].tolist(),
                        }
                        parent = os.path.dirname(os.path.abspath(out_path))
                        if parent:
                            os.makedirs(parent, exist_ok=True)
                        with open(out_path, "w", encoding="utf-8") as fh:
                            fh.write(dumps_rule(rule).rstrip("\n"))
                            fh.write("\n")
                        print(f"solution found ({quality}): wrote {out_path}", flush=True)
                    if best is not None and (best["bdist"] > 0.0) and a.stop_any:
                        return
    if best is None:
        print("no solution found", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
