#!/usr/bin/env python3
"""GPU-accelerated (PyTorch FP64) S6-symmetric cubature search on the cube [-1, 1]^3 for odd degrees.

Accelerates the rotated BCC Chebyshev equilibrium lattice solver (code/cube_cheb_s6.py)
on CUDA GPUs (such as NVIDIA A100 with FP64 Tensor Cores) while maintaining IEEE-754
double precision throughout. All 1D Legendre polynomial jets, S6-invariant basis
contractions, Jacobian assembly, normal-equation GEMM (H = J^T J), Cholesky solves,
geodesic acceleration, minimum-norm Gauss-Newton polishing, S6 nullspace L2 weight
minimization, and monomial residual verification run on the target device.

Supports single-configuration deterministic solves (compatible with cube_cheb_s6.py),
optional seeded coordinate perturbations (--noise/--seed), and multi-configuration GPU
sweeps (--angles/--r0s/--pnorms/--node-list) that reuse the compiled basis on GPU and
emit a standalone single-run reproduce command for every discovered rule.

Usage:
    python code_gpu/cube_cheb_s6_gpu.py --degree 55 --nodes 7510 --angle 6 --r0 0.2 --pnorm 12 --lam0 0.5 --geo-tau 0.05 --coords plain --out rule.json
    python code_gpu/cube_cheb_s6_gpu.py --degree 55 --node-list 7511,7510,7509 --angles 6,5,7,4,8 --r0s 0.2,0.25,0.3,0.35 --pnorms 12 --coords plain --lam0 0.5 --geo-tau 0.05 --out rule.json
"""
import argparse
import json
import math
import os
import shlex
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.join(ROOT, "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from rule_io import dumps_rule


def resolve_device(device_name):
    """Return the torch.device requested by the user."""
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    dev = torch.device(device_name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return dev


def legendre_values_t(n, x, sc):
    """Evaluate orthonormal Legendre polynomials P_0..P_n on [-1, 1] (residual-only)."""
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


def legendre_eval_t(n, x, sc):
    """Evaluate orthonormal Legendre polynomials P_k(x) and P_k'(x) on [-1, 1]."""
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
    """Evaluate orthonormal P_k(x), P_k'(x), and exact P_k''(x) on [-1, 1]."""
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


class CubeS6BasisGPU:
    """Orthonormal S6-invariant polynomial basis on [-1, 1]^3 in PyTorch FP64."""

    def __init__(self, n, device):
        self.n = n
        self.device = device
        triples = []
        for a in range(n + 1):
            for b in range(n + 1 - a):
                for c in range(n + 1 - a - b):
                    if (a + b + c) % 2 != 0:
                        continue
                    cyc_min = min((a, b, c), (b, c, a), (c, a, b))
                    if (a, b, c) == cyc_min:
                        sc = 1.0 / 3.0 if (a == b == c) else 1.0 / math.sqrt(3.0)
                        triples.append((a, b, c, sc))
        self.M = len(triples)
        self.a_idx = torch.tensor([t[0] for t in triples], dtype=torch.long, device=device)
        self.b_idx = torch.tensor([t[1] for t in triples], dtype=torch.long, device=device)
        self.c_idx = torch.tensor([t[2] for t in triples], dtype=torch.long, device=device)
        self.sc1 = torch.tensor([t[3] for t in triples], dtype=torch.float64, device=device)
        self.sc = self.sc1.unsqueeze(1)
        self.rhs = torch.zeros(self.M, dtype=torch.float64, device=device)
        self.rhs[0] = 2.0 * math.sqrt(2.0)
        self.leg_sc = torch.sqrt(
            (2.0 * torch.arange(n + 1, dtype=torch.float64, device=device) + 1.0) / 2.0
        ).unsqueeze(1)
        # Precompute unique (i, j) pairs with i + j <= n for fast GEMM contractions.
        pairs = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
        pmap = {p: idx for idx, p in enumerate(pairs)}
        self.pa = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
        self.pb = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
        a_list = [t[0] for t in triples]
        b_list = [t[1] for t in triples]
        c_list = [t[2] for t in triples]
        self.p_ab = torch.tensor([pmap[(i, j)] for i, j in zip(a_list, b_list)], dtype=torch.long, device=device)
        self.p_bc = torch.tensor([pmap[(i, j)] for i, j in zip(b_list, c_list)], dtype=torch.long, device=device)
        self.p_ca = torch.tensor([pmap[(i, j)] for i, j in zip(c_list, a_list)], dtype=torch.long, device=device)
        zero1 = torch.zeros(1, dtype=torch.float64, device=device)
        self.v_origin = self.eval_values(zero1, zero1, zero1)[:, 0].contiguous()

    def eval_values(self, x, y, z):
        """Return S6-invariant basis values V for generic orbit representatives."""
        Px = legendre_values_t(self.n, x, self.leg_sc)
        Py = legendre_values_t(self.n, y, self.leg_sc)
        Pz = legendre_values_t(self.n, z, self.leg_sc)
        XY = Px[self.pa] * Py[self.pb]
        return self.sc * (
            XY[self.p_ab] * Pz[self.c_idx]
            + XY[self.p_bc] * Pz[self.a_idx]
            + XY[self.p_ca] * Pz[self.b_idx]
        )

    def contract_values(self, x, y, z, w):
        """Fast GEMM contraction V(x, y, z) @ w using (n+1)(n+2)/2 pair matrix."""
        Px = legendre_values_t(self.n, x, self.leg_sc)
        Py = legendre_values_t(self.n, y, self.leg_sc)
        Pz = legendre_values_t(self.n, z, self.leg_sc)
        XY = Px[self.pa] * Py[self.pb]
        T = XY @ (Pz * w.unsqueeze(0)).T
        return self.sc1 * (
            T[self.p_ab, self.c_idx]
            + T[self.p_bc, self.a_idx]
            + T[self.p_ca, self.b_idx]
        )

    def contract_d2(
        self,
        Px,
        dPx,
        ddPx,
        Py,
        dPy,
        ddPy,
        Pz,
        dPz,
        ddPz,
        w6,
        dx,
        dy,
        dz,
    ):
        """Fast GEMM contraction for the spatial 2nd-derivative terms in d2r."""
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
        T = S1 @ (Pz * w6.unsqueeze(0)).T
        P0 = Px[pa] * Py[pb]
        T.addmm_(P0, (Az * w6.unsqueeze(0)).T)
        S2 = Bx[pa] * Py[pb]
        S2.add_(Px[pa] * By[pb])
        T.addmm_(S2, (Bz * (2.0 * w6).unsqueeze(0)).T)
        return self.sc1 * (
            T[self.p_ab, self.c_idx]
            + T[self.p_bc, self.a_idx]
            + T[self.p_ca, self.b_idx]
        )

    def eval_diag_values(self, t):
        """Return S6-invariant basis values V for diagonal points (t, t, t)."""
        Pt = legendre_values_t(self.n, t, self.leg_sc)
        return (3.0 * self.sc) * (Pt[self.a_idx] * Pt[self.b_idx] * Pt[self.c_idx])

    def eval_and_grad(self, x, y, z):
        """Return V and partial derivatives Vx, Vy, Vz for generic orbits."""
        Px, dPx = legendre_eval_t(self.n, x, self.leg_sc)
        Py, dPy = legendre_eval_t(self.n, y, self.leg_sc)
        Pz, dPz = legendre_eval_t(self.n, z, self.leg_sc)
        a = self.a_idx
        b = self.b_idx
        c = self.c_idx
        p_ab = self.p_ab
        p_bc = self.p_bc
        p_ca = self.p_ca
        XY = Px[self.pa] * Py[self.pb]
        dXY = dPx[self.pa] * Py[self.pb]
        XdY = Px[self.pa] * dPy[self.pb]
        Pzc = Pz[c]
        Pza = Pz[a]
        Pzb = Pz[b]
        V = self.sc * (XY[p_ab] * Pzc + XY[p_bc] * Pza + XY[p_ca] * Pzb)
        Vx = self.sc * (dXY[p_ab] * Pzc + dXY[p_bc] * Pza + dXY[p_ca] * Pzb)
        Vy = self.sc * (XdY[p_ab] * Pzc + XdY[p_bc] * Pza + XdY[p_ca] * Pzb)
        Vz = self.sc * (XY[p_ab] * dPz[c] + XY[p_bc] * dPz[a] + XY[p_ca] * dPz[b])
        return V, Vx, Vy, Vz

    def eval_jet(self, x, y, z):
        """Return V, Vx, Vy, Vz and 1D Legendre jets for exact 2nd derivatives."""
        Px, dPx, ddPx = legendre_eval2_t(self.n, x, self.leg_sc)
        Py, dPy, ddPy = legendre_eval2_t(self.n, y, self.leg_sc)
        Pz, dPz, ddPz = legendre_eval2_t(self.n, z, self.leg_sc)
        a = self.a_idx
        b = self.b_idx
        c = self.c_idx
        p_ab = self.p_ab
        p_bc = self.p_bc
        p_ca = self.p_ca
        XY = Px[self.pa] * Py[self.pb]
        dXY = dPx[self.pa] * Py[self.pb]
        XdY = Px[self.pa] * dPy[self.pb]
        Pzc = Pz[c]
        Pza = Pz[a]
        Pzb = Pz[b]
        V = self.sc * (XY[p_ab] * Pzc + XY[p_bc] * Pza + XY[p_ca] * Pzb)
        Vx = self.sc * (dXY[p_ab] * Pzc + dXY[p_bc] * Pza + dXY[p_ca] * Pzb)
        Vy = self.sc * (XdY[p_ab] * Pzc + XdY[p_bc] * Pza + XdY[p_ca] * Pzb)
        Vz = self.sc * (XY[p_ab] * dPz[c] + XY[p_bc] * dPz[a] + XY[p_ca] * dPz[b])
        return V, Vx, Vy, Vz, Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz

    def eval_diag_grad(self, t):
        """Return V and dV/dt for diagonal points (t, t, t)."""
        Pt, dPt = legendre_eval_t(self.n, t, self.leg_sc)
        pa = Pt[self.a_idx]
        pb = Pt[self.b_idx]
        pc = Pt[self.c_idx]
        da = dPt[self.a_idx]
        db = dPt[self.b_idx]
        dc = dPt[self.c_idx]
        s3 = 3.0 * self.sc
        Vd = s3 * (pa * pb * pc)
        Vdt = s3 * (da * pb * pc + pa * db * pc + pa * pb * dc)
        return Vd, Vdt

    def eval_diag_jet(self, t):
        """Return V, dV/dt, and exact d^2V/dt^2 for diagonal points (t, t, t)."""
        Pt, dPt, ddPt = legendre_eval2_t(self.n, t, self.leg_sc)
        pa = Pt[self.a_idx]
        pb = Pt[self.b_idx]
        pc = Pt[self.c_idx]
        da = dPt[self.a_idx]
        db = dPt[self.b_idx]
        dc = dPt[self.c_idx]
        fa = ddPt[self.a_idx]
        fb = ddPt[self.b_idx]
        fc = ddPt[self.c_idx]
        s3 = 3.0 * self.sc
        Vd = s3 * (pa * pb * pc)
        Vdt = s3 * (da * pb * pc + pa * db * pc + pa * pb * dc)
        Vdtt = s3 * (
            fa * pb * pc
            + pa * fb * pc
            + pa * pb * fc
            + 2.0 * (da * db * pc + da * pb * dc + pa * db * dc)
        )
        return Vd, Vdt, Vdtt


def rot_111(angle_deg):
    """3x3 rotation matrix around the (1, 1, 1) body diagonal by angle_deg."""
    th = math.radians(angle_deg)
    ca = math.cos(th)
    sa = math.sin(th)
    u = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    K = np.array(
        [
            [0.0, -u[2], u[1]],
            [u[2], 0.0, -u[0]],
            [-u[1], u[0], 0.0],
        ]
    )
    return ca * np.eye(3) + sa * K + (1.0 - ca) * np.outer(u, u)


def _bcc_sorted_orbits(est_nodes, angle_deg, has_centre, pnorm=0.0):
    """Generate S6-unique BCC orbits sorted by (L_p or L_infinity, L_2) after twist."""
    R = rot_111(angle_deg)
    rad = int(math.ceil(((0.5 * est_nodes) ** (1.0 / 3.0)) * 1.25)) + 3
    g = np.arange(-rad, rad + 1, dtype=float)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    offs = 0.0 if has_centre else 0.25
    P = np.vstack([P + offs, P + 0.5 + offs])
    P = P[np.sum(P * P, axis=1) > 1e-12]
    U = P @ R.T
    is_diag = (np.abs(U[:, 0] - U[:, 1]) < 1e-8) & (np.abs(U[:, 1] - U[:, 2]) < 1e-8)
    Ud = U[is_diag]
    Ud = Ud[Ud[:, 0] > 1e-8]
    Ug = U[~is_diag]
    imgs = np.stack(
        [
            Ug,
            Ug[:, [1, 2, 0]],
            Ug[:, [2, 0, 1]],
            -Ug,
            -Ug[:, [1, 2, 0]],
            -Ug[:, [2, 0, 1]],
        ],
        axis=1,
    )
    scores = imgs[:, :, 0] * 1e8 + imgs[:, :, 1] * 1e4 + imgs[:, :, 2]
    best_idx = np.argmax(scores, axis=1)
    reps = imgs[np.arange(len(Ug)), best_idx]
    _, uniq_i = np.unique(np.round(reps, 6), axis=0, return_index=True)
    reps = reps[uniq_i]
    if len(Ud) > 0:
        _, ud_i = np.unique(np.round(Ud[:, 0], 6), return_index=True)
        Ud = Ud[ud_i]
    orbs = []
    for r in reps:
        if pnorm > 0.0:
            key1 = round(float(np.sum(np.abs(r) ** pnorm) ** (1.0 / pnorm)), 7)
        else:
            key1 = round(float(np.max(np.abs(r))), 7)
        l2 = float(np.linalg.norm(r))
        orbs.append((key1, l2, 0, r))
    s3 = math.sqrt(3.0)
    diag_fac = (3.0 ** (1.0 / pnorm)) if pnorm > 0.0 else 1.0
    for r in Ud:
        tval = float(r[0])
        orbs.append((round(diag_fac * tval, 7), s3 * tval, 1, r))
    orbs.sort(key=lambda item: (item[0], item[1]))
    return orbs


def _orbits_to_nodes(n, gen_u, diag_u, has_centre, r0_fac, noise=0.0, seed=0):
    """Map selected angle-space orbits into [-1, 1]^3 with equilibrium weights."""
    gu = np.array(gen_u, dtype=float)
    du = np.array(diag_u, dtype=float)
    umax = float(np.abs(gu).max()) if len(gu) > 0 else 0.0
    if len(du) > 0:
        umax = max(umax, float(np.abs(du).max()))
    scale = 2.0 * math.pi / n
    hw = 0.5 * math.pi - r0_fac * scale
    gu = gu * (hw / umax)
    du = du * (hw / umax)
    if noise > 0.0:
        rng = np.random.default_rng(seed)
        h_step = noise * (math.pi / (n + 2))
        gu = np.clip(gu + rng.normal(0.0, h_step, size=gu.shape), -hw, hw)
        if len(du) > 0:
            du = np.clip(du + rng.normal(0.0, h_step, size=du.shape), 1e-4, hw)
    xg = np.sin(gu[:, 0])
    yg = np.sin(gu[:, 1])
    zg = np.sin(gu[:, 2])
    td = np.sin(du)
    wg_raw = np.sqrt(
        np.maximum(1e-12, (1.0 - xg * xg) * (1.0 - yg * yg) * (1.0 - zg * zg))
    )
    wd_raw = np.sqrt(np.maximum(1e-12, (1.0 - td * td) ** 3))
    wc_raw = 1.0 if has_centre else 0.0
    tot = 6.0 * float(wg_raw.sum()) + 2.0 * float(wd_raw.sum()) + wc_raw
    wg = 8.0 * wg_raw / tot
    wd = 8.0 * wd_raw / tot
    wc = 8.0 * wc_raw / tot
    return xg, yg, zg, wg, td, wd, wc


def bcc_cheb_start(n, nodes, angle_deg, r0_fac, pnorm=0.0, noise=0.0, seed=0):
    """Deterministic (or seeded) rotated BCC Chebyshev start with exact node count N."""
    has_centre = (nodes % 2 == 1)
    orbs = _bcc_sorted_orbits(nodes, angle_deg, has_centre, pnorm=pnorm)
    gen_u = []
    diag_u = []
    cur_n = 1 if has_centre else 0
    idx = 0
    while idx < len(orbs) and cur_n < nodes:
        _, _, isd, rep = orbs[idx]
        idx += 1
        if isd == 0:
            gen_u.append(rep)
            cur_n += 6
        else:
            diag_u.append(float(rep[0]))
            cur_n += 2
    diff = cur_n - nodes
    if diff == 2:
        if len(diag_u) > 0:
            diag_u.pop()
            cur_n -= 2
        else:
            gen_u.pop()
            cur_n -= 6
            while idx < len(orbs) and cur_n < nodes:
                _, _, isd, rep = orbs[idx]
                idx += 1
                if isd == 1:
                    diag_u.append(float(rep[0]))
                    cur_n += 2
    elif diff == 4:
        gen_u.pop()
        cur_n -= 6
        while idx < len(orbs) and cur_n < nodes:
            _, _, isd, rep = orbs[idx]
            idx += 1
            if isd == 1:
                diag_u.append(float(rep[0]))
                cur_n += 2
    if cur_n != nodes:
        raise ValueError(f"could not construct exact BCC S6 start for N={nodes}")
    xg, yg, zg, wg, td, wd, wc = _orbits_to_nodes(
        n, gen_u, diag_u, has_centre, r0_fac, noise=noise, seed=seed
    )
    return xg, yg, zg, wg, td, wd, has_centre, wc


def bcc_natural_nodes(n, target_unk, angle_deg, has_centre, pnorm=0.0):
    """Return the natural BCC S6 node count reaching at least target_unk unknowns."""
    est_nodes = int(1.6 * target_unk) + 20
    orbs = _bcc_sorted_orbits(est_nodes, angle_deg, has_centre, pnorm=pnorm)
    unk = 1 if has_centre else 0
    cur_n = 1 if has_centre else 0
    for _, _, isd, _ in orbs:
        if unk >= target_unk:
            break
        if isd == 0:
            unk += 4
            cur_n += 6
        else:
            unk += 2
            cur_n += 2
    return cur_n


def _to_t(arr, device):
    """Convert a NumPy float array to a contiguous float64 tensor on device."""
    return torch.as_tensor(np.asarray(arr, dtype=np.float64), dtype=torch.float64, device=device)


@torch.no_grad()
def solve_s6_lm_gpu(
    B,
    x0,
    y0,
    z0,
    wg0,
    td0,
    wd0,
    has_centre,
    wc0,
    steps,
    win,
    lam0,
    geo=True,
    alpha=0.75,
    bold=2,
    geo_tau=0.0,
    lam_down=1.5,
    lam_up=5.0,
    verbose=False,
):
    """GPU Marquardt-scaled LM with PI-by-construction sin(s) map and exact geodesic acceleration."""
    dev = B.device
    kg = len(x0)
    kd = len(td0)
    parts = [
        np.arcsin(np.clip(x0, -0.999999, 0.999999)),
        np.arcsin(np.clip(y0, -0.999999, 0.999999)),
        np.arcsin(np.clip(z0, -0.999999, 0.999999)),
        np.sqrt(np.maximum(wg0, 1e-14)),
    ]
    if kd > 0:
        parts.append(np.arcsin(np.clip(td0, -0.999999, 0.999999)))
        parts.append(np.sqrt(np.maximum(wd0, 1e-14)))
    if has_centre:
        parts.append(np.array([math.sqrt(max(wc0, 1e-14))]))
    q = _to_t(np.concatenate(parts), dev)
    v_origin = B.v_origin if has_centre else None
    nvar = q.numel()
    Jbuf = torch.empty((B.M, nvar), dtype=torch.float64, device=dev)

    def eval_res(vec):
        x = torch.sin(vec[:kg])
        y = torch.sin(vec[kg:2 * kg])
        z = torch.sin(vec[2 * kg:3 * kg])
        vg = vec[3 * kg:4 * kg]
        r = 6.0 * B.contract_values(x, y, z, vg * vg) - B.rhs
        off = 4 * kg
        if kd > 0:
            td = torch.sin(vec[off:off + kd])
            vd = vec[off + kd:off + 2 * kd]
            Vd = B.eval_diag_values(td)
            r = r + 2.0 * (Vd @ (vd * vd))
            off += 2 * kd
        if has_centre:
            vc = vec[off]
            r = r + v_origin * (vc * vc)
        return r

    def eval_full(vec, need_jet):
        sx = vec[:kg]
        sy = vec[kg:2 * kg]
        sz = vec[2 * kg:3 * kg]
        vg = vec[3 * kg:4 * kg]
        x = torch.sin(sx)
        y = torch.sin(sy)
        z = torch.sin(sz)
        cx = torch.cos(sx)
        cy = torch.cos(sy)
        cz = torch.cos(sz)
        wg = vg * vg
        if need_jet:
            V, Vx, Vy, Vz, Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz = B.eval_jet(x, y, z)
        else:
            V, Vx, Vy, Vz = B.eval_and_grad(x, y, z)
            Px = dPx = ddPx = Py = dPy = ddPy = Pz = dPz = ddPz = None
        r = 6.0 * (V @ wg) - B.rhs
        Jbuf[:, :kg] = Vx * (6.0 * wg * cx).unsqueeze(0)
        Jbuf[:, kg:2 * kg] = Vy * (6.0 * wg * cy).unsqueeze(0)
        Jbuf[:, 2 * kg:3 * kg] = Vz * (6.0 * wg * cz).unsqueeze(0)
        Jbuf[:, 3 * kg:4 * kg] = V * (12.0 * vg).unsqueeze(0)
        off = 4 * kg
        dstate = None
        if kd > 0:
            st = vec[off:off + kd]
            vd = vec[off + kd:off + 2 * kd]
            td = torch.sin(st)
            ctd = torch.cos(st)
            wd = vd * vd
            if need_jet:
                Vd, Vdt, Vdtt = B.eval_diag_jet(td)
                dstate = (td, ctd, vd, wd, Vd, Vdt, Vdtt)
            else:
                Vd, Vdt = B.eval_diag_grad(td)
            r = r + 2.0 * (Vd @ wd)
            Jbuf[:, off:off + kd] = Vdt * (2.0 * wd * ctd).unsqueeze(0)
            Jbuf[:, off + kd:off + 2 * kd] = Vd * (4.0 * vd).unsqueeze(0)
            off += 2 * kd
        if has_centre:
            vc = vec[off]
            r = r + v_origin * (vc * vc)
            Jbuf[:, off] = v_origin * (2.0 * vc)
        if need_jet:
            state = (
                x, y, z, cx, cy, cz, vg, wg,
                Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz,
                V, Vx, Vy, Vz, dstate,
            )
        else:
            state = None
        return r, Jbuf, state

    def d2r(state, vel):
        (
            x, y, z, cx, cy, cz, vg, wg,
            Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz,
            V, Vx, Vy, Vz, dstate,
        ) = state
        dsx = vel[:kg]
        dsy = vel[kg:2 * kg]
        dsz = vel[2 * kg:3 * kg]
        dvg = vel[3 * kg:4 * kg]
        dx = cx * dsx
        dy = cy * dsy
        dz = cz * dsz
        cV = 12.0 * (dvg * dvg)
        cVx = 24.0 * vg * dvg * dx - 6.0 * wg * x * (dsx * dsx)
        cVy = 24.0 * vg * dvg * dy - 6.0 * wg * y * (dsy * dsy)
        cVz = 24.0 * vg * dvg * dz - 6.0 * wg * z * (dsz * dsz)
        out = (V @ cV) + (Vx @ cVx) + (Vy @ cVy) + (Vz @ cVz)
        out = out + B.contract_d2(
            Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz, 6.0 * wg, dx, dy, dz
        )
        off = 4 * kg
        if kd > 0:
            td, ctd, vd, wd, Vd, Vdt, Vdtt = dstate
            dst = vel[off:off + kd]
            dvd = vel[off + kd:off + 2 * kd]
            dt = ctd * dst
            out = out + (Vd @ (4.0 * dvd * dvd))
            out = out + (Vdt @ (8.0 * vd * dvd * dt - 2.0 * wd * td * dst * dst))
            out = out + (Vdtt @ (2.0 * wd * dt * dt))
            off += 2 * kd
        if has_centre:
            dvc = vel[off]
            out = out + v_origin * (2.0 * dvc * dvc)
        return out

    t_start = time.time()
    geo_active = geo and (geo_tau <= 0.0)
    r, J, state = eval_full(q, geo_active)
    cost = float(torch.dot(r, r).item())
    r_init = math.sqrt(cost)
    best_cost = cost
    best_q = q.clone()
    lam = lam0
    hist = [best_cost]
    prev_step = None
    cur_bold = bold
    restarted = False
    used = 0

    for it in range(steps):
        used = it + 1
        if geo and not geo_active and math.sqrt(cost) < geo_tau:
            geo_active = True
            r, J, state = eval_full(q, True)
        g = J.T @ r
        H = J.T @ J
        diag = H.diagonal()
        dmax = float(diag.max().item()) + 1e-300
        dscale = diag + 1e-12 * dmax
        accepted = False
        for _ in range(25):
            Hd = H.clone()
            Hd.diagonal().add_(dscale, alpha=lam)
            L, info = torch.linalg.cholesky_ex(Hd, upper=False)
            if int(info.item()) != 0:
                lam *= 10.0
                continue
            vel = -torch.cholesky_solve(g.unsqueeze(1), L, upper=False).squeeze(1)
            step = vel
            used_accel = False
            if geo_active and alpha > 0.0:
                rpp = d2r(state, vel)
                accel = -torch.cholesky_solve((J.T @ rpp).unsqueeze(1), L, upper=False).squeeze(1)
                nv = math.sqrt(float(torch.dot(dscale, vel * vel).item()))
                na = math.sqrt(float(torch.dot(dscale, accel * accel).item()))
                if nv > 0.0 and na <= alpha * nv:
                    step = vel + 0.5 * accel
                    used_accel = True
            qn = q + step
            rn = eval_res(qn)
            cn = float(torch.dot(rn, rn).item())
            if used_accel:
                qv = q + vel
                rv = eval_res(qv)
                cv = float(torch.dot(rv, rv).item())
                if not math.isfinite(cn) or cv < cn:
                    qn = qv
                    cn = cv
                    step = vel
            ok = False
            uphill = False
            if math.isfinite(cn):
                if cn < cost:
                    ok = True
                elif geo_active and cur_bold > 0 and prev_step is not None:
                    sn1 = math.sqrt(float(torch.dot(dscale, step * step).item()))
                    sn0 = math.sqrt(float(torch.dot(dscale, prev_step * prev_step).item()))
                    if sn1 > 0.0 and sn0 > 0.0:
                        cos_b = float(torch.dot(dscale, step * prev_step).item()) / (sn1 * sn0)
                        cos_b = max(-1.0, min(1.0, cos_b))
                        if cos_b > 0.0 and ((1.0 - cos_b) ** cur_bold) * cn <= best_cost:
                            ok = True
                            uphill = True
            if ok:
                q = qn
                r, J, state = eval_full(q, geo_active)
                cost = float(torch.dot(r, r).item())
                if cost < best_cost:
                    best_cost = cost
                    best_q = q.clone()
                prev_step = step
                if not uphill:
                    factor = lam_down if geo_active else (1.0 / 0.3)
                    lam = max(lam / factor, 1e-15)
                accepted = True
                break
            lam *= lam_up
        hist.append(best_cost)
        if verbose and (used <= 5 or used % 10 == 0 or math.sqrt(best_cost) < 1e-13):
            dt = time.time() - t_start
            print(
                f"  it={used:4d} res={math.sqrt(best_cost):.3e} cur={math.sqrt(cost):.3e} "
                f"lam={lam:.1e} geo={int(geo_active)} ({dt:.1f}s)",
                flush=True,
            )
        if math.sqrt(best_cost) < 1e-13:
            break
        stagnated = not accepted
        if not stagnated and win > 0 and len(hist) > win:
            if math.sqrt(best_cost) > 0.995 * math.sqrt(hist[-1 - win]):
                stagnated = True
        if stagnated:
            if geo_active and not restarted and cost > 1.01 * best_cost:
                restarted = True
                q = best_q.clone()
                r, J, state = eval_full(q, True)
                cost = best_cost
                lam = min(lam, 1e-4)
                cur_bold = 0
                prev_step = None
                hist = [best_cost]
                continue
            break

    q_np = best_q.cpu().numpy()
    xg = np.sin(q_np[:kg])
    yg = np.sin(q_np[kg:2 * kg])
    zg = np.sin(q_np[2 * kg:3 * kg])
    wg = q_np[3 * kg:4 * kg] ** 2
    off = 4 * kg
    if kd > 0:
        td = np.sin(q_np[off:off + kd])
        wd = q_np[off + kd:off + 2 * kd] ** 2
        off += 2 * kd
    else:
        td = np.array([], dtype=float)
        wd = np.array([], dtype=float)
    wc = float(q_np[off] ** 2) if has_centre else 0.0
    return r_init, math.sqrt(best_cost), used, xg, yg, zg, wg, td, wd, wc


@torch.no_grad()
def solve_s6_plain_gpu(
    B,
    x0,
    y0,
    z0,
    wg0,
    td0,
    wd0,
    has_centre,
    wc0,
    steps,
    win,
    lam0,
    geo=True,
    alpha=0.75,
    bold=2,
    geo_tau=0.05,
    lam_down=1.5,
    lam_up=5.0,
    xmax=1.12,
    pull_b=None,
    pull_wt=1.0,
    verbose=False,
):
    """GPU fold-free Marquardt-scaled geodesic LM in plain (x, y, z, v^2) coordinates."""
    dev = B.device
    kg = len(x0)
    kd = len(td0)
    parts = [
        x0.copy(),
        y0.copy(),
        z0.copy(),
        np.sqrt(np.maximum(wg0, 1e-14)),
    ]
    if kd > 0:
        parts.append(td0.copy())
        parts.append(np.sqrt(np.maximum(wd0, 1e-14)))
    if has_centre:
        parts.append(np.array([math.sqrt(max(wc0, 1e-14))]))
    q = _to_t(np.concatenate(parts), dev)
    v_origin = B.v_origin if has_centre else None
    if kd > 0:
        coord_idx = torch.cat(
            [
                torch.arange(0, 3 * kg, dtype=torch.long, device=dev),
                torch.arange(4 * kg, 4 * kg + kd, dtype=torch.long, device=dev),
            ]
        )
    else:
        coord_idx = torch.arange(0, 3 * kg, dtype=torch.long, device=dev)
    nvar = q.numel()
    Jbuf = torch.empty((B.M, nvar), dtype=torch.float64, device=dev)

    def pen_cost(vec):
        xc = vec[coord_idx]
        exc = torch.clamp(torch.abs(xc) - pull_b, min=0.0)
        return float(torch.dot(exc, exc).item()) * (pull_wt * pull_wt)

    def eval_moment_res(vec):
        if coord_idx.numel() > 0 and float(torch.abs(vec[coord_idx]).max().item()) > xmax:
            return None
        x = vec[:kg]
        y = vec[kg:2 * kg]
        z = vec[2 * kg:3 * kg]
        vg = vec[3 * kg:4 * kg]
        r = 6.0 * B.contract_values(x, y, z, vg * vg) - B.rhs
        off = 4 * kg
        if kd > 0:
            td = vec[off:off + kd]
            vd = vec[off + kd:off + 2 * kd]
            Vd = B.eval_diag_values(td)
            r = r + 2.0 * (Vd @ (vd * vd))
            off += 2 * kd
        if has_centre:
            vc = vec[off]
            r = r + v_origin * (vc * vc)
        return r

    def eval_cost(vec):
        rm = eval_moment_res(vec)
        if rm is None:
            return math.inf
        val = float(torch.dot(rm, rm).item())
        if pull_b is not None:
            val += pen_cost(vec)
        return val

    def eval_full(vec, need_jet):
        x = vec[:kg]
        y = vec[kg:2 * kg]
        z = vec[2 * kg:3 * kg]
        vg = vec[3 * kg:4 * kg]
        wg = vg * vg
        if need_jet:
            V, Vx, Vy, Vz, Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz = B.eval_jet(x, y, z)
        else:
            V, Vx, Vy, Vz = B.eval_and_grad(x, y, z)
            Px = dPx = ddPx = Py = dPy = ddPy = Pz = dPz = ddPz = None
        r = 6.0 * (V @ wg) - B.rhs
        Jbuf[:, :kg] = Vx * (6.0 * wg).unsqueeze(0)
        Jbuf[:, kg:2 * kg] = Vy * (6.0 * wg).unsqueeze(0)
        Jbuf[:, 2 * kg:3 * kg] = Vz * (6.0 * wg).unsqueeze(0)
        Jbuf[:, 3 * kg:4 * kg] = V * (12.0 * vg).unsqueeze(0)
        off = 4 * kg
        dstate = None
        if kd > 0:
            td = vec[off:off + kd]
            vd = vec[off + kd:off + 2 * kd]
            wd = vd * vd
            if need_jet:
                Vd, Vdt, Vdtt = B.eval_diag_jet(td)
                dstate = (vd, wd, Vd, Vdt, Vdtt)
            else:
                Vd, Vdt = B.eval_diag_grad(td)
            r = r + 2.0 * (Vd @ wd)
            Jbuf[:, off:off + kd] = Vdt * (2.0 * wd).unsqueeze(0)
            Jbuf[:, off + kd:off + 2 * kd] = Vd * (4.0 * vd).unsqueeze(0)
            off += 2 * kd
        if has_centre:
            vc = vec[off]
            r = r + v_origin * (vc * vc)
            Jbuf[:, off] = v_origin * (2.0 * vc)
        if need_jet:
            state = (
                vg, wg,
                Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz,
                V, Vx, Vy, Vz, dstate,
            )
        else:
            state = None
        return r, Jbuf, state

    def d2r(state, vel):
        (
            vg, wg,
            Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz,
            V, Vx, Vy, Vz, dstate,
        ) = state
        dx = vel[:kg]
        dy = vel[kg:2 * kg]
        dz = vel[2 * kg:3 * kg]
        dvg = vel[3 * kg:4 * kg]
        out = (
            (V @ (12.0 * dvg * dvg))
            + (Vx @ (24.0 * vg * dvg * dx))
            + (Vy @ (24.0 * vg * dvg * dy))
            + (Vz @ (24.0 * vg * dvg * dz))
        )
        out = out + B.contract_d2(
            Px, dPx, ddPx, Py, dPy, ddPy, Pz, dPz, ddPz, 6.0 * wg, dx, dy, dz
        )
        off = 4 * kg
        if kd > 0:
            vd, wd, Vd, Vdt, Vdtt = dstate
            dt = vel[off:off + kd]
            dvd = vel[off + kd:off + 2 * kd]
            out = out + (Vd @ (4.0 * dvd * dvd))
            out = out + (Vdt @ (8.0 * vd * dvd * dt))
            out = out + (Vdtt @ (2.0 * wd * dt * dt))
            off += 2 * kd
        if has_centre:
            dvc = vel[off]
            out = out + v_origin * (2.0 * dvc * dvc)
        return out

    t_start = time.time()
    geo_active = geo and (geo_tau <= 0.0)
    rm, Jm, state = eval_full(q, geo_active)
    mom_sq = float(torch.dot(rm, rm).item())
    r_init = math.sqrt(mom_sq)
    cost = mom_sq + (pen_cost(q) if pull_b is not None else 0.0)
    best_cost = cost
    best_q = q.clone()
    lam = lam0
    hist = [best_cost]
    prev_step = None
    cur_bold = bold
    restarted = False
    used = 0

    for it in range(steps):
        used = it + 1
        if geo and not geo_active and math.sqrt(cost) < geo_tau:
            geo_active = True
            rm, Jm, state = eval_full(q, True)
        g = Jm.T @ rm
        H = Jm.T @ Jm
        if pull_b is not None:
            xc = q[coord_idx]
            active = torch.abs(xc) > pull_b
            if bool(active.any().item()):
                ai = coord_idx[active]
                xca = xc[active]
                exc = (torch.abs(xca) - pull_b) * torch.sign(xca)
                pw2 = pull_wt * pull_wt
                g[ai] = g[ai] + pw2 * exc
                H[ai, ai] = H[ai, ai] + pw2
        diag = H.diagonal()
        dmax = float(diag.max().item()) + 1e-300
        dscale = diag + 1e-12 * dmax
        accepted = False
        for _ in range(25):
            Hd = H.clone()
            Hd.diagonal().add_(dscale, alpha=lam)
            L, info = torch.linalg.cholesky_ex(Hd, upper=False)
            if int(info.item()) != 0:
                lam *= 10.0
                continue
            vel = -torch.cholesky_solve(g.unsqueeze(1), L, upper=False).squeeze(1)
            step = vel
            used_accel = False
            if geo_active and alpha > 0.0:
                rpp = d2r(state, vel)
                accel = -torch.cholesky_solve((Jm.T @ rpp).unsqueeze(1), L, upper=False).squeeze(1)
                nv = math.sqrt(float(torch.dot(dscale, vel * vel).item()))
                na = math.sqrt(float(torch.dot(dscale, accel * accel).item()))
                if nv > 0.0 and na <= alpha * nv:
                    step = vel + 0.5 * accel
                    used_accel = True
            qn = q + step
            cn = eval_cost(qn)
            if used_accel:
                qv = q + vel
                cv = eval_cost(qv)
                if not math.isfinite(cn) or cv < cn:
                    qn = qv
                    cn = cv
                    step = vel
            ok = False
            uphill = False
            if math.isfinite(cn):
                if cn < cost:
                    ok = True
                elif geo_active and cur_bold > 0 and prev_step is not None:
                    sn1 = math.sqrt(float(torch.dot(dscale, step * step).item()))
                    sn0 = math.sqrt(float(torch.dot(dscale, prev_step * prev_step).item()))
                    if sn1 > 0.0 and sn0 > 0.0:
                        cos_b = float(torch.dot(dscale, step * prev_step).item()) / (sn1 * sn0)
                        cos_b = max(-1.0, min(1.0, cos_b))
                        if cos_b > 0.0 and ((1.0 - cos_b) ** cur_bold) * cn <= best_cost:
                            ok = True
                            uphill = True
            if ok:
                q = qn
                rm, Jm, state = eval_full(q, geo_active)
                cost = float(torch.dot(rm, rm).item())
                if pull_b is not None:
                    cost += pen_cost(q)
                if cost < best_cost:
                    best_cost = cost
                    best_q = q.clone()
                prev_step = step
                if not uphill:
                    factor = lam_down if geo_active else (1.0 / 0.3)
                    lam = max(lam / factor, 1e-15)
                accepted = True
                break
            lam *= lam_up
        hist.append(best_cost)
        if verbose and (used <= 5 or used % 10 == 0 or math.sqrt(best_cost) < 1e-13):
            dt = time.time() - t_start
            mx = float(torch.abs(q[coord_idx]).max().item()) if coord_idx.numel() > 0 else 0.0
            print(
                f"  it={used:4d} tot={math.sqrt(best_cost):.3e} mom={float(torch.linalg.norm(rm).item()):.3e} "
                f"bd={1.0 - mx:+.2e} lam={lam:.1e} geo={int(geo_active)} ({dt:.1f}s)",
                flush=True,
            )
        if math.sqrt(best_cost) < 1e-13:
            break
        stagnated = not accepted
        if not stagnated and win > 0 and len(hist) > win:
            if math.sqrt(best_cost) > 0.995 * math.sqrt(hist[-1 - win]):
                stagnated = True
        if stagnated:
            if geo_active and not restarted and cost > 1.01 * best_cost:
                restarted = True
                q = best_q.clone()
                rm, Jm, state = eval_full(q, True)
                cost = best_cost
                lam = min(lam, 1e-4)
                cur_bold = 0
                prev_step = None
                hist = [best_cost]
                continue
            break

    rm_best = eval_moment_res(best_q)
    mom_res = float(torch.linalg.norm(rm_best).item()) if rm_best is not None else math.inf
    q_np = best_q.cpu().numpy()
    xg = q_np[:kg].copy()
    yg = q_np[kg:2 * kg].copy()
    zg = q_np[2 * kg:3 * kg].copy()
    wg = q_np[3 * kg:4 * kg] ** 2
    off = 4 * kg
    if kd > 0:
        td = q_np[off:off + kd].copy()
        wd = q_np[off + kd:off + 2 * kd] ** 2
        off += 2 * kd
    else:
        td = np.array([], dtype=float)
        wd = np.array([], dtype=float)
    wc = float(q_np[off] ** 2) if has_centre else 0.0
    return r_init, mom_res, used, xg, yg, zg, wg, td, wd, wc


def expand_s6(xg, yg, zg, wg, td, wd, has_centre, wc):
    """Expand S6 orbit representatives to full node and weight arrays."""
    nodes = []
    weights = []
    for xi, yi, zi, wi in zip(xg, yg, zg, wg):
        x = float(xi)
        y = float(yi)
        z = float(zi)
        w = float(wi)
        nodes.append([x, y, z])
        nodes.append([y, z, x])
        nodes.append([z, x, y])
        nodes.append([-x, -y, -z])
        nodes.append([-y, -z, -x])
        nodes.append([-z, -x, -y])
        weights.extend([w] * 6)
    for ti, wi in zip(td, wd):
        t = float(ti)
        w = float(wi)
        nodes.append([t, t, t])
        nodes.append([-t, -t, -t])
        weights.extend([w, w])
    if has_centre:
        nodes.append([0.0, 0.0, 0.0])
        weights.append(float(wc))
    return np.array(nodes), np.array(weights)


def merge_close_diag(td, wd, tol):
    """Merge pairs of near-coincident diagonal 2-orbits along (1, 1, 1)."""
    if len(td) < 2 or tol <= 0.0:
        return td, wd, 0
    order = np.argsort(np.abs(td))
    ts = np.abs(td[order])
    ws = wd[order]
    out_t = []
    out_w = []
    merged = 0
    i = 0
    while i < len(ts):
        if i + 1 < len(ts) and abs(ts[i + 1] - ts[i]) * math.sqrt(3.0) < tol:
            wsum = float(ws[i] + ws[i + 1])
            tavg = float(ws[i] * ts[i] + ws[i + 1] * ts[i + 1]) / wsum
            out_t.append(tavg)
            out_w.append(wsum)
            merged += 1
            i += 2
        else:
            out_t.append(float(ts[i]))
            out_w.append(float(ws[i]))
            i += 1
    return np.array(out_t, dtype=float), np.array(out_w, dtype=float), merged


@torch.no_grad()
def _assemble_linear_J(B, x_t, y_t, z_t, w_t, t_t, wd_t, has_centre):
    """Assemble the Jacobian in plain (x, y, z, w) orbit coordinates on GPU."""
    kg = x_t.numel()
    kd = t_t.numel()
    nvar = 4 * kg + 2 * kd + (1 if has_centre else 0)
    J = torch.empty((B.M, nvar), dtype=torch.float64, device=B.device)
    V, Vx, Vy, Vz = B.eval_and_grad(x_t, y_t, z_t)
    J[:, :kg] = Vx * (6.0 * w_t).unsqueeze(0)
    J[:, kg:2 * kg] = Vy * (6.0 * w_t).unsqueeze(0)
    J[:, 2 * kg:3 * kg] = Vz * (6.0 * w_t).unsqueeze(0)
    J[:, 3 * kg:4 * kg] = V * 6.0
    off = 4 * kg
    if kd > 0:
        Vd, Vdt = B.eval_diag_grad(t_t)
        J[:, off:off + kd] = Vdt * (2.0 * wd_t).unsqueeze(0)
        J[:, off + kd:off + 2 * kd] = Vd * 2.0
        off += 2 * kd
    if has_centre:
        J[:, off] = B.v_origin
    return J


@torch.no_grad()
def _eval_linear_r(B, x_t, y_t, z_t, w_t, t_t, wd_t, has_centre, wc):
    """Evaluate S6 moment residual in plain (x, y, z, w) coordinates on GPU."""
    r = 6.0 * B.contract_values(x_t, y_t, z_t, w_t) - B.rhs
    if t_t.numel() > 0:
        r = r + 2.0 * (B.eval_diag_values(t_t) @ wd_t)
    if has_centre:
        r = r + B.v_origin * wc
    return r


@torch.no_grad()
def gn_polish_gpu(B, xg, yg, zg, wg, td, wd, has_centre, wc, steps=3):
    """GPU minimum-norm Gauss-Newton steps in (x, y, z, w) to reach machine floor."""
    dev = B.device
    kg = len(xg)
    kd = len(td)
    x_t = _to_t(xg, dev)
    y_t = _to_t(yg, dev)
    z_t = _to_t(zg, dev)
    w_t = _to_t(wg, dev)
    t_t = _to_t(td, dev)
    wd_t = _to_t(wd, dev)
    cur_r = _eval_linear_r(B, x_t, y_t, z_t, w_t, t_t, wd_t, has_centre, wc)
    cur_norm = float(torch.linalg.norm(cur_r).item())
    for _ in range(steps):
        J = _assemble_linear_J(B, x_t, y_t, z_t, w_t, t_t, wd_t, has_centre)
        G = J @ J.T
        L, info = torch.linalg.cholesky_ex(G, upper=False)
        if int(info.item()) != 0:
            break
        dq = -(J.T @ torch.cholesky_solve(cur_r.unsqueeze(1), L, upper=False).squeeze(1))
        x1 = x_t + dq[:kg]
        y1 = y_t + dq[kg:2 * kg]
        z1 = z_t + dq[2 * kg:3 * kg]
        w1 = w_t + dq[3 * kg:4 * kg]
        off = 4 * kg
        if kd > 0:
            t1 = t_t + dq[off:off + kd]
            wd1 = wd_t + dq[off + kd:off + 2 * kd]
            off += 2 * kd
        else:
            t1 = t_t
            wd1 = wd_t
        wc1 = wc + float(dq[off].item()) if has_centre else wc
        if float(w1.min().item()) <= 0.0:
            break
        if kd > 0 and float(wd1.min().item()) <= 0.0:
            break
        if has_centre and wc1 <= 0.0:
            break
        mx = max(
            float(torch.abs(x1).max().item()),
            float(torch.abs(y1).max().item()),
            float(torch.abs(z1).max().item()),
        )
        if kd > 0:
            mx = max(mx, float(torch.abs(t1).max().item()))
        if mx >= 1.0 - 1e-8:
            break
        r1 = _eval_linear_r(B, x1, y1, z1, w1, t1, wd1, has_centre, wc1)
        n1 = float(torch.linalg.norm(r1).item())
        if not math.isfinite(n1) or n1 >= cur_norm:
            break
        x_t = x1
        y_t = y1
        z_t = z1
        w_t = w1
        t_t = t1
        wd_t = wd1
        wc = wc1
        cur_r = r1
        cur_norm = n1
    return (
        cur_norm,
        x_t.cpu().numpy(),
        y_t.cpu().numpy(),
        z_t.cpu().numpy(),
        w_t.cpu().numpy(),
        t_t.cpu().numpy(),
        wd_t.cpu().numpy(),
        wc,
    )


@torch.no_grad()
def nullspace_lift_minw_gpu(
    B,
    xg,
    yg,
    zg,
    wg,
    td,
    wd,
    has_centre,
    wc,
    steps=12,
    min_bdist=2e-4,
    verbose=False,
):
    """GPU S6 nullspace steps to lift minimum orbit weight for Krawczyk conditioning."""
    dev = B.device
    kg = len(xg)
    kd = len(td)
    unk = 4 * kg + 2 * kd + (1 if has_centre else 0)
    if unk <= B.M or steps <= 0:
        return xg, yg, zg, wg, td, wd, wc

    def min_weight(w1, wd1, wc1):
        mw = float(w1.min())
        if kd > 0:
            mw = min(mw, float(wd1.min()))
        if has_centre:
            mw = min(mw, float(wc1))
        return mw

    def max_coord(x1, y1, z1, t1):
        mx = max(float(np.abs(x1).max()), float(np.abs(y1).max()), float(np.abs(z1).max()))
        if kd > 0:
            mx = max(mx, float(np.abs(t1).max()))
        return mx

    cap = 1.0 - min_bdist
    for step in range(steps):
        x_t = _to_t(xg, dev)
        y_t = _to_t(yg, dev)
        z_t = _to_t(zg, dev)
        w_t = _to_t(wg, dev)
        t_t = _to_t(td, dev)
        wd_t = _to_t(wd, dev)
        J = _assemble_linear_J(B, x_t, y_t, z_t, w_t, t_t, wd_t, has_centre)
        G = J @ J.T
        L, info = torch.linalg.cholesky_ex(G, upper=False)
        if int(info.item()) != 0:
            break
        wmin = min_weight(wg, wd, wc)
        g = torch.zeros(unk, dtype=torch.float64, device=dev)
        g[3 * kg:4 * kg] = (wmin / w_t) ** 5
        off = 4 * kg
        if kd > 0:
            g[off + kd:off + 2 * kd] = (wmin / wd_t) ** 5
            off += 2 * kd
        if has_centre:
            g[off] = (wmin / wc) ** 5
        d_null = g - J.T @ torch.cholesky_solve((J @ g).unsqueeze(1), L, upper=False).squeeze(1)
        d_np = d_null.cpu().numpy()
        dn_x = float(np.abs(d_np[:3 * kg]).max())
        if kd > 0:
            dn_x = max(dn_x, float(np.abs(d_np[4 * kg:4 * kg + kd]).max()))
        if dn_x <= 1e-18:
            break
        accepted = False
        for scale in (5e-3, 2e-3, 1e-3, 4e-4, 1e-4):
            s = scale / dn_x
            x1 = xg + s * d_np[:kg]
            y1 = yg + s * d_np[kg:2 * kg]
            z1 = zg + s * d_np[2 * kg:3 * kg]
            w1 = wg + s * d_np[3 * kg:4 * kg]
            off = 4 * kg
            if kd > 0:
                t1 = td + s * d_np[off:off + kd]
                wd1 = wd + s * d_np[off + kd:off + 2 * kd]
                off += 2 * kd
            else:
                t1 = td
                wd1 = wd
            wc1 = wc + float(s * d_np[off]) if has_centre else wc
            if min_weight(w1, wd1, wc1) <= 0.0:
                continue
            if max_coord(x1, y1, z1, t1) >= cap:
                continue
            r_chk = _eval_linear_r(
                B, _to_t(x1, dev), _to_t(y1, dev), _to_t(z1, dev),
                _to_t(w1, dev), _to_t(t1, dev), _to_t(wd1, dev), has_centre, wc1,
            )
            if float(torch.linalg.norm(r_chk).item()) > 1e-2:
                continue
            res_p, xp, yp, zp, wp, tp, wdp, wcp = gn_polish_gpu(
                B, x1, y1, z1, w1, t1, wd1, has_centre, wc1, steps=3
            )
            if (
                res_p < 1e-13
                and min_weight(wp, wdp, wcp) > wmin
                and max_coord(xp, yp, zp, tp) < cap
            ):
                xg = xp
                yg = yp
                zg = zp
                wg = wp
                td = tp
                wd = wdp
                wc = wcp
                accepted = True
                if verbose:
                    bd = 1.0 - max_coord(xg, yg, zg, td)
                    print(
                        f"  lift step={step:2d} scale={scale:.1e} min_w={min_weight(wg, wd, wc):.4e} bdist={bd:.3e}",
                        flush=True,
                    )
                break
        if not accepted:
            break
    return xg, yg, zg, wg, td, wd, wc


@torch.no_grad()
def nullspace_min_l2_gpu(
    B,
    xg,
    yg,
    zg,
    wg,
    td,
    wd,
    has_centre,
    wc,
    steps=15,
    verbose=False,
):
    """GPU S6 nullspace L2 weight minimization keeping boundary distance non-shrinking."""
    dev = B.device
    kg = len(xg)
    kd = len(td)
    unk = 4 * kg + 2 * kd + (1 if has_centre else 0)
    if unk <= B.M or steps <= 0:
        return xg, yg, zg, wg, td, wd, wc

    def sum_w2(w1, wd1, wc1):
        val = 6.0 * float(np.dot(w1, w1))
        if kd > 0:
            val += 2.0 * float(np.dot(wd1, wd1))
        if has_centre:
            val += float(wc1 * wc1)
        return val

    def max_coord(x1, y1, z1, t1):
        mx = max(float(np.abs(x1).max()), float(np.abs(y1).max()), float(np.abs(z1).max()))
        if kd > 0:
            mx = max(mx, float(np.abs(t1).max()))
        return mx

    def min_weight(w1, wd1, wc1):
        mw = float(w1.min())
        if kd > 0:
            mw = min(mw, float(wd1.min()))
        if has_centre:
            mw = min(mw, float(wc1))
        return mw

    orig_cap = max_coord(xg, yg, zg, td)
    cur_l2 = sum_w2(wg, wd, wc)
    for step in range(steps):
        x_t = _to_t(xg, dev)
        y_t = _to_t(yg, dev)
        z_t = _to_t(zg, dev)
        w_t = _to_t(wg, dev)
        t_t = _to_t(td, dev)
        wd_t = _to_t(wd, dev)
        J = _assemble_linear_J(B, x_t, y_t, z_t, w_t, t_t, wd_t, has_centre)
        G = J @ J.T
        L, info = torch.linalg.cholesky_ex(G, upper=False)
        if int(info.item()) != 0:
            break
        g = torch.zeros(unk, dtype=torch.float64, device=dev)
        g[3 * kg:4 * kg] = -12.0 * w_t
        off = 4 * kg
        if kd > 0:
            g[off + kd:off + 2 * kd] = -4.0 * wd_t
            off += 2 * kd
        if has_centre:
            g[off] = -2.0 * wc
        d_null = g - J.T @ torch.cholesky_solve((J @ g).unsqueeze(1), L, upper=False).squeeze(1)
        d_np = d_null.cpu().numpy()
        dn_x = float(np.abs(d_np[:3 * kg]).max())
        if kd > 0:
            dn_x = max(dn_x, float(np.abs(d_np[4 * kg:4 * kg + kd]).max()))
        if dn_x <= 1e-18:
            break
        accepted = False
        for scale in (2e-2, 5e-3, 2e-3, 5e-4, 1e-4):
            s = scale / dn_x
            x1 = xg + s * d_np[:kg]
            y1 = yg + s * d_np[kg:2 * kg]
            z1 = zg + s * d_np[2 * kg:3 * kg]
            w1 = wg + s * d_np[3 * kg:4 * kg]
            off = 4 * kg
            if kd > 0:
                t1 = td + s * d_np[off:off + kd]
                wd1 = wd + s * d_np[off + kd:off + 2 * kd]
                off += 2 * kd
            else:
                t1 = td
                wd1 = wd
            wc1 = wc + float(s * d_np[off]) if has_centre else wc
            if min_weight(w1, wd1, wc1) <= 0.0:
                continue
            if max_coord(x1, y1, z1, t1) > orig_cap:
                continue
            res_p, xp, yp, zp, wp, tp, wdp, wcp = gn_polish_gpu(
                B, x1, y1, z1, w1, t1, wd1, has_centre, wc1, steps=3
            )
            new_l2 = sum_w2(wp, wdp, wcp)
            if (
                res_p < 1e-13
                and new_l2 < cur_l2 * (1.0 - 1e-12)
                and max_coord(xp, yp, zp, tp) <= orig_cap
                and min_weight(wp, wdp, wcp) >= 0.98 * min_weight(wg, wd, wc)
            ):
                xg = xp
                yg = yp
                zg = zp
                wg = wp
                td = tp
                wd = wdp
                wc = wcp
                cur_l2 = new_l2
                accepted = True
                if verbose:
                    print(
                        f"  l2 step={step:2d} scale={scale:.1e} sum_w2={cur_l2:.8e} "
                        f"min_w={min_weight(wg, wd, wc):.4e} bdist={1.0 - max_coord(xg, yg, zg, td):.3e}",
                        flush=True,
                    )
                break
        if not accepted:
            break
    return xg, yg, zg, wg, td, wd, wc


@torch.no_grad()
def monomial_residual_gpu(n, nodes, weights, device):
    """Maximum |sum w x^a y^b z^c - int x^a y^b z^c| / 8 over all a + b + c <= n."""
    pts = torch.as_tensor(nodes, dtype=torch.float64, device=device)
    w = torch.as_tensor(weights, dtype=torch.float64, device=device)
    count = pts.shape[0]
    xp = torch.ones((n + 1, count), dtype=torch.float64, device=device)
    yp = torch.ones((n + 1, count), dtype=torch.float64, device=device)
    zp = torch.ones((n + 1, count), dtype=torch.float64, device=device)
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    for k in range(1, n + 1):
        xp[k] = xp[k - 1] * x
        yp[k] = yp[k - 1] * y
        zp[k] = zp[k - 1] * z
    pairs = [(a, b) for a in range(n + 1) for b in range(n + 1 - a)]
    pa = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
    pb = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
    XYw = (xp[pa] * yp[pb]) * w.unsqueeze(0)
    T = XYw @ zp.T
    a_col = pa.unsqueeze(1)
    b_col = pb.unsqueeze(1)
    c_row = torch.arange(n + 1, dtype=torch.long, device=device).unsqueeze(0)
    valid = (a_col + b_col + c_row) <= n
    even = ((a_col % 2) == 0) & ((b_col % 2) == 0) & ((c_row % 2) == 0)
    denom = ((a_col + 1) * (b_col + 1) * (c_row + 1)).to(torch.float64)
    exact = torch.where(even, 8.0 / denom, torch.zeros_like(denom))
    err = torch.where(valid, torch.abs(T - exact) / 8.0, torch.zeros_like(T))
    return float(err.max().item())


def run_single(B, a, target_nodes, angle, r0, pnorm, noise, seed):
    """Execute one full solve configuration and return (ok, info_dict)."""
    use_geo = not a.no_geo
    t0 = time.time()
    xg0, yg0, zg0, wg0, td0, wd0, has_centre, wc0 = bcc_cheb_start(
        a.degree, target_nodes, angle, r0, pnorm=pnorm, noise=noise, seed=seed
    )
    if a.coords == "sin":
        r0_val, res, used, xg, yg, zg, wg, td, wd, wc = solve_s6_lm_gpu(
            B,
            xg0,
            yg0,
            zg0,
            wg0,
            td0,
            wd0,
            has_centre,
            wc0,
            a.steps,
            a.win,
            a.lam0,
            geo=use_geo,
            alpha=a.alpha,
            bold=a.bold,
            geo_tau=a.geo_tau,
            verbose=a.verbose,
        )
    else:
        r0_val, res, used, xg, yg, zg, wg, td, wd, wc = solve_s6_plain_gpu(
            B,
            xg0,
            yg0,
            zg0,
            wg0,
            td0,
            wd0,
            has_centre,
            wc0,
            a.steps,
            a.win,
            a.lam0,
            geo=use_geo,
            alpha=a.alpha,
            bold=a.bold,
            geo_tau=a.geo_tau,
            xmax=a.xmax,
            pull_b=None,
            verbose=a.verbose,
        )
        nodes_p1, _ = expand_s6(xg, yg, zg, wg, td, wd, has_centre, wc)
        mx_p1 = float(np.abs(nodes_p1).max())
        if res < 1e-12 and mx_p1 >= 1.0 - a.pull_margin and a.pull_steps > 0:
            _, res, it2, xg, yg, zg, wg, td, wd, wc = solve_s6_plain_gpu(
                B,
                xg,
                yg,
                zg,
                wg,
                td,
                wd,
                has_centre,
                wc,
                a.pull_steps,
                a.win,
                a.pull_lam0,
                geo=use_geo,
                alpha=a.alpha,
                bold=a.bold,
                geo_tau=0.0,
                xmax=a.xmax,
                pull_b=1.0 - a.pull_margin,
                pull_wt=a.pull_weight,
                verbose=a.verbose,
            )
            used += it2
            nodes_p2, _ = expand_s6(xg, yg, zg, wg, td, wd, has_centre, wc)
            mx_p2 = float(np.abs(nodes_p2).max())
            if res >= 1e-12 and mx_p2 < 1.0 - 1e-7:
                _, res3, it3, x3, y3, z3, w3, t3, wd3, wc3 = solve_s6_plain_gpu(
                    B,
                    xg,
                    yg,
                    zg,
                    wg,
                    td,
                    wd,
                    has_centre,
                    wc,
                    a.steps,
                    a.win,
                    a.pull_lam0,
                    geo=use_geo,
                    alpha=a.alpha,
                    bold=a.bold,
                    geo_tau=0.0,
                    xmax=1.0 - 1e-7,
                    pull_b=None,
                    verbose=a.verbose,
                )
                used += it3
                nodes_p3, _ = expand_s6(x3, y3, z3, w3, t3, wd3, has_centre, wc3)
                if res3 < 1e-12 and float(np.abs(nodes_p3).max()) < 1.0 - 1e-7:
                    res = res3
                    xg = x3
                    yg = y3
                    zg = z3
                    wg = w3
                    td = t3
                    wd = wd3
                    wc = wc3
                else:
                    _, res, it4, xg, yg, zg, wg, td, wd, wc = solve_s6_lm_gpu(
                        B,
                        xg,
                        yg,
                        zg,
                        wg,
                        td,
                        wd,
                        has_centre,
                        wc,
                        a.steps,
                        a.win,
                        a.pull_lam0,
                        geo=use_geo,
                        alpha=a.alpha,
                        bold=a.bold,
                        geo_tau=0.0,
                        verbose=a.verbose,
                    )
                    used += it4
    if a.merge_tol > 0.0 and res < 1e-12:
        td_m, wd_m, n_merged = merge_close_diag(td, wd, a.merge_tol)
        if n_merged > 0:
            res, xg, yg, zg, wg, td, wd, wc = gn_polish_gpu(
                B, xg, yg, zg, wg, td_m, wd_m, has_centre, wc, steps=5
            )
            if res >= 1e-12:
                _, res, it_m, xg, yg, zg, wg, td, wd, wc = solve_s6_plain_gpu(
                    B,
                    xg,
                    yg,
                    zg,
                    wg,
                    td,
                    wd,
                    has_centre,
                    wc,
                    40,
                    a.win,
                    1e-6,
                    geo=use_geo,
                    alpha=a.alpha,
                    bold=a.bold,
                    geo_tau=0.0,
                    xmax=1.0 - 1e-7,
                    pull_b=None,
                    verbose=a.verbose,
                )
                used += it_m
    if a.coords == "plain" and res < 1e-12:
        res, xg, yg, zg, wg, td, wd, wc = gn_polish_gpu(
            B, xg, yg, zg, wg, td, wd, has_centre, wc, steps=3
        )
    if a.lift_steps > 0 and res < 1e-12:
        xg, yg, zg, wg, td, wd, wc = nullspace_lift_minw_gpu(
            B,
            xg,
            yg,
            zg,
            wg,
            td,
            wd,
            has_centre,
            wc,
            steps=a.lift_steps,
            min_bdist=a.lift_bdist,
            verbose=a.verbose,
        )
        res, xg, yg, zg, wg, td, wd, wc = gn_polish_gpu(
            B, xg, yg, zg, wg, td, wd, has_centre, wc, steps=2
        )
    if a.l2_steps > 0 and res < 1e-12:
        xg, yg, zg, wg, td, wd, wc = nullspace_min_l2_gpu(
            B,
            xg,
            yg,
            zg,
            wg,
            td,
            wd,
            has_centre,
            wc,
            steps=a.l2_steps,
            verbose=a.verbose,
        )
        res, xg, yg, zg, wg, td, wd, wc = gn_polish_gpu(
            B, xg, yg, zg, wg, td, wd, has_centre, wc, steps=2
        )
    nodes, weights = expand_s6(xg, yg, zg, wg, td, wd, has_centre, wc)
    final_nodes = len(nodes)
    unk = 4 * len(xg) + 2 * len(td) + (1 if has_centre else 0)
    merr = monomial_residual_gpu(a.degree, nodes, weights, B.device)
    min_w = float(weights.min())
    bdist = float(1.0 - np.abs(nodes).max())
    elapsed = time.time() - t0
    print(
        f"cube_gpu deg={a.degree} N={final_nodes} (gen={len(xg)} diag={len(td)} c={int(has_centre)} "
        f"unk={unk}/{B.M}) ang={angle} r0={r0} p={pnorm} noise={noise} seed={seed} coords={a.coords}: "
        f"init={r0_val:.3e} -> res={res:.2e} monom={merr:.2e} min_w={min_w:.3e} "
        f"bdist={bdist:.3e} it={used} ({elapsed:.2f}s)",
        flush=True,
    )
    ok = (res < 1e-12 and merr < 1e-11 and min_w > 0.0 and bdist > 0.0)
    info = {
        "nodes": nodes,
        "weights": weights,
        "final_nodes": final_nodes,
        "target_nodes": target_nodes,
        "angle": angle,
        "r0": r0,
        "pnorm": pnorm,
        "noise": noise,
        "seed": seed,
        "res": res,
        "merr": merr,
        "min_w": min_w,
        "bdist": bdist,
        "used": used,
        "elapsed": elapsed,
    }
    return ok, info


def build_reproduce_cmd(a, info, out_path):
    """Build the standalone single-run command string for a discovered rule."""
    args = [
        "--degree", str(a.degree),
        "--nodes", str(info["target_nodes"]),
        "--angle", f"{info['angle']:.17g}",
        "--r0", f"{info['r0']:.17g}",
        "--steps", str(a.steps),
        "--win", str(a.win),
    ]
    if info["pnorm"] > 0.0:
        args.extend(["--pnorm", f"{info['pnorm']:.17g}"])
    if info["noise"] > 0.0:
        args.extend(["--noise", f"{info['noise']:.17g}", "--seed", str(info["seed"])])
    if a.lam0 != 1e-2:
        args.extend(["--lam0", f"{a.lam0:.17g}"])
    if a.no_geo:
        args.append("--no-geo")
    else:
        if a.alpha != 0.75:
            args.extend(["--alpha", f"{a.alpha:.17g}"])
        if a.bold != 2:
            args.extend(["--bold", str(a.bold)])
        if a.geo_tau != 0.0:
            args.extend(["--geo-tau", f"{a.geo_tau:.17g}"])
    if a.coords != "sin":
        args.extend(["--coords", a.coords])
        if a.pull_margin != 5e-4:
            args.extend(["--pull-margin", f"{a.pull_margin:.17g}"])
        if a.pull_weight != 1.0:
            args.extend(["--pull-weight", f"{a.pull_weight:.17g}"])
        if a.pull_steps != 120:
            args.extend(["--pull-steps", str(a.pull_steps)])
        if a.pull_lam0 != 1e-3:
            args.extend(["--pull-lam0", f"{a.pull_lam0:.17g}"])
        if a.xmax != 1.12:
            args.extend(["--xmax", f"{a.xmax:.17g}"])
    if a.merge_tol > 0.0:
        args.extend(["--merge-tol", f"{a.merge_tol:.17g}"])
    if a.lift_steps > 0:
        args.extend(["--lift-steps", str(a.lift_steps)])
        if a.lift_bdist != 2e-4:
            args.extend(["--lift-bdist", f"{a.lift_bdist:.17g}"])
    if a.l2_steps > 0:
        args.extend(["--l2-steps", str(a.l2_steps)])
    args.extend(["--out", out_path])
    return "python code_gpu/cube_cheb_s6_gpu.py " + shlex.join(args)


def write_rule_file(a, info, out_path):
    """Write a verified PI rule JSON with full metadata and reproduce field."""
    final_nodes = info["final_nodes"]
    target_nodes = info["target_nodes"]
    rule_id = f"CA-C3-{a.degree:02d}-{final_nodes}-PI-MPC"
    cmd = build_reproduce_cmd(a, info, out_path)
    use_geo = not a.no_geo
    solver_desc = (
        "GPU FP64 geodesic-accelerated Marquardt-scaled Levenberg-Marquardt"
        if use_geo
        else "GPU FP64 Marquardt-scaled Levenberg-Marquardt"
    )
    if a.coords == "plain":
        solver_desc += " in fold-free (x, y, z, v^2) coordinates with boundary hinge pull"
    if final_nodes < target_nodes:
        solver_desc += f" and post-solve merging of coincident diagonal orbits ({target_nodes} -> {final_nodes})"
    if a.lift_steps > 0:
        solver_desc += f" plus {a.lift_steps} S6 nullspace min-weight lifting steps"
    if a.l2_steps > 0:
        solver_desc += f" plus {a.l2_steps} S6 nullspace L2 weight minimization steps"
    norm_desc = f", L_{info['pnorm']:.17g} cutoff" if info["pnorm"] > 0.0 else ""
    noise_desc = (
        f", seeded noise {info['noise']:.17g} (seed {info['seed']})"
        if info["noise"] > 0.0
        else " (no randomness)"
    )
    record = {
        "id": rule_id,
        "family": "minimal_pointcount_for_degree_n_PI",
        "domain": "cube",
        "dimension": 3,
        "degree": a.degree,
        "points": final_nodes,
        "quality": "PI",
        "origin": "found",
        "method": (
            f"S6-symmetric rotated BCC Chebyshev equilibrium lattice start "
            f"(angle {info['angle']:.17g} deg around (1,1,1), boundary offset {info['r0']:.17g} * 2*pi/n"
            f"{norm_desc}, equilibrium weights{noise_desc}) solved directly with {solver_desc}"
        ),
        "author": "Antigravity (AI-assisted)",
        "reproduce": {
            "script": "code_gpu/cube_cheb_s6_gpu.py",
            "seed": int(info["seed"]),
            "command": cmd,
        },
        "status": "proven",
        "residual_reported": info["merr"],
        "nodes": [[float(p[0]), float(p[1]), float(p[2])] for p in info["nodes"]],
        "weights": [float(wt) for wt in info["weights"]],
    }
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(dumps_rule(record).rstrip("\n"))
        fh.write("\n")
    print(f"solution found: wrote {out_path}", flush=True)


def parse_float_list(text):
    """Parse a comma-separated list of floats."""
    return [float(tok.strip()) for tok in text.split(",") if tok.strip()]


def parse_int_list(text):
    """Parse a comma-separated list of integers."""
    return [int(tok.strip()) for tok in text.split(",") if tok.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree", type=int, required=True, help="odd polynomial degree n")
    ap.add_argument("--nodes", type=int, default=0, help="exact node count N (0 to infer from --extra-unk)")
    ap.add_argument("--node-list", type=str, default="", help="comma-separated node counts N to sweep")
    ap.add_argument("--extra-unk", type=int, default=0, help="surplus unknowns above M_S6 when --nodes is omitted")
    ap.add_argument("--centre", action="store_true", help="include centre node when inferring N from --extra-unk")
    ap.add_argument("--no-centre", action="store_true", help="omit centre node when inferring N from --extra-unk")
    ap.add_argument("--angle", type=float, default=8.0, help="chiral (1,1,1) twist angle in degrees")
    ap.add_argument("--angles", type=str, default="", help="comma-separated twist angles for GPU sweep")
    ap.add_argument("--r0", type=float, default=0.35, help="boundary offset in units of 2*pi/n")
    ap.add_argument("--r0s", type=str, default="", help="comma-separated r0 values for GPU sweep")
    ap.add_argument("--pnorm", type=float, default=0.0, help="L_p orbit cutoff norm (0 for L_infinity)")
    ap.add_argument("--pnorms", type=str, default="", help="comma-separated pnorm values for GPU sweep")
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian angle noise in units of pi/(n+2)")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for --noise (0 for deterministic)")
    ap.add_argument("--seeds", type=str, default="", help="comma-separated seeds for GPU sweep")
    ap.add_argument("--steps", type=int, default=500, help="maximum LM iterations")
    ap.add_argument("--win", type=int, default=35, help="stagnation window (0 to disable)")
    ap.add_argument("--lam0", type=float, default=1e-2, help="initial LM damping")
    ap.add_argument("--no-geo", action="store_true", help="disable geodesic acceleration and bold uphill steps")
    ap.add_argument("--alpha", type=float, default=0.75, help="geodesic acceleration ratio cap |a|/|v|")
    ap.add_argument("--bold", type=int, default=2, help="Transtrum uphill boldness exponent (0 to disable)")
    ap.add_argument("--geo-tau", type=float, default=0.0, help="residual threshold to activate geodesic phase")
    ap.add_argument("--coords", choices=("sin", "plain"), default="sin", help="coordinate map: sin or plain")
    ap.add_argument("--pull-margin", type=float, default=5e-4, help="target interior margin for --coords plain")
    ap.add_argument("--pull-weight", type=float, default=1.0, help="hinge penalty weight for --coords plain")
    ap.add_argument("--pull-steps", type=int, default=120, help="maximum LM iterations for phase 2 pull")
    ap.add_argument("--pull-lam0", type=float, default=1e-3, help="initial LM damping for phase 2 pull")
    ap.add_argument("--xmax", type=float, default=1.12, help="coordinate escape cap for --coords plain")
    ap.add_argument("--merge-tol", type=float, default=0.0, help="Euclidean tolerance for merging diagonal orbits")
    ap.add_argument("--lift-steps", type=int, default=0, help="post-solve S6 nullspace min-weight lift steps")
    ap.add_argument("--lift-bdist", type=float, default=2e-4, help="boundary distance floor during --lift-steps")
    ap.add_argument("--l2-steps", type=int, default=0, help="post-solve S6 nullspace L2 minimization steps")
    ap.add_argument("--stop-first", action="store_true", help="stop sweep after the first valid PI rule at each N")
    ap.add_argument("--stop-any", action="store_true", help="stop entire sweep after the first valid PI rule")
    ap.add_argument("--device", type=str, default="auto", help="PyTorch device: auto, cuda, or cpu")
    ap.add_argument("--verbose", action="store_true", help="print iteration progress")
    ap.add_argument("--out", required=True, help="output atlas JSON path (or pattern with {N} for sweeps)")
    a = ap.parse_args()
    if a.degree % 2 == 0:
        raise ValueError("degree must be odd for S6-symmetric cube rules")
    device = resolve_device(a.device)
    if device.type == "cuda":
        dev_name = torch.cuda.get_device_name(device)
    else:
        dev_name = "cpu"
    t_basis = time.time()
    B = CubeS6BasisGPU(a.degree, device)
    print(
        f"CubeS6BasisGPU deg={a.degree} M_S6={B.M} device={dev_name} ({time.time() - t_basis:.2f}s)",
        flush=True,
    )
    angles = parse_float_list(a.angles) if a.angles else [a.angle]
    r0s = parse_float_list(a.r0s) if a.r0s else [a.r0]
    pnorms = parse_float_list(a.pnorms) if a.pnorms else [a.pnorm]
    seeds = parse_int_list(a.seeds) if a.seeds else [a.seed]
    if a.node_list:
        node_targets = parse_int_list(a.node_list)
    elif a.nodes > 0:
        node_targets = [a.nodes]
    else:
        if a.centre and a.no_centre:
            raise ValueError("cannot pass both --centre and --no-centre")
        if a.centre:
            hc = True
        elif a.no_centre:
            hc = False
        else:
            hc = (a.degree % 4 == 3)
        node_targets = [
            bcc_natural_nodes(a.degree, B.M + a.extra_unk, angles[0], hc, pnorm=pnorms[0])
        ]
    is_sweep = (
        len(node_targets) > 1
        or len(angles) > 1
        or len(r0s) > 1
        or len(pnorms) > 1
        or len(seeds) > 1
    )
    best_info = None
    for target_nodes in node_targets:
        found_at_n = False
        for pnorm in pnorms:
            for angle in angles:
                for r0 in r0s:
                    for seed in seeds:
                        ok, info = run_single(B, a, target_nodes, angle, r0, pnorm, a.noise, seed)
                        if not ok:
                            continue
                        found_at_n = True
                        better = False
                        if best_info is None:
                            better = True
                        elif info["final_nodes"] < best_info["final_nodes"]:
                            better = True
                        elif (
                            info["final_nodes"] == best_info["final_nodes"]
                            and info["bdist"] > best_info["bdist"]
                            and info["min_w"] >= 0.9 * best_info["min_w"]
                        ):
                            better = True
                        if better:
                            best_info = info
                            out_path = a.out.replace("{N}", str(info["final_nodes"]))
                            write_rule_file(a, info, out_path)
                        if a.stop_first or a.stop_any:
                            break
                    if found_at_n and (a.stop_first or a.stop_any):
                        break
                if found_at_n and (a.stop_first or a.stop_any):
                    break
            if found_at_n and (a.stop_first or a.stop_any):
                break
        if found_at_n and a.stop_any:
            break
        if found_at_n and a.stop_first and not is_sweep:
            break
    if best_info is None:
        print("no solution found", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
