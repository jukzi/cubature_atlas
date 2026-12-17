#!/usr/bin/env python3
"""GPU-accelerated (PyTorch FP64) chained tetrahedron orbit elimination and demotion.

Accelerates code/tetra_orbit_chain.py on CUDA GPUs (such as NVIDIA A100 with FP64
Tensor Cores) while preserving full IEEE-754 double precision:
1. Vectorized 3D real analytic Dubiner basis on GPU:
   Packs the Jacobi recurrences H (alpha = 2p + 1) and S (alpha = 2s + 2) into
   3D tensors so all p and s recurrences advance in O(n) batched GPU operations.
2. Fused layer-by-layer invariant projection on GPU:
   Evaluates each total-degree layer d = 0..n directly from the 1D/2D recurrence
   tables and immediately projects onto the G-invariant subspace via GEMM, avoiding
   materialization of the O(N * n^3) unprojected Dubiner derivative matrices.
3. Vectorized orbit-to-Duffy Jacobian contraction, column-scaled projected LM
   (normal-equation GEMM + cuSOLVER Cholesky), GPU nullspace extraction (complete QR
   with SVD fallback), GPU orbit-space L2 weight minimization, and GPU monomial check.

Usage:
    git checkout 0f6605129d1beb7637d860717b6582f70696289a -- rules/minimal_pointcount_for_degree_n_PI/tetra/CA-T3-64-12673-PI-MPC.json
    python code_gpu/tetra_orbit_chain_gpu.py 64 rules/minimal_pointcount_for_degree_n_PI/tetra/CA-T3-64-12673-PI-MPC.json --group a4 --seed 64001 --order yield --batch 6 --tries 12 --pull-inside 2e-6 --l2 --write-atlas-json --out /tmp/tet64
"""
import argparse
import json
import math
import shlex
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import qr as scipy_qr
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for extra_dir in (ROOT / "code", ROOT / "tools"):
    if str(extra_dir) not in sys.path:
        sys.path.insert(0, str(extra_dir))

from rule_io import dumps_rule
from rule_io import unpack_rule
import sym_elim as se
from tetra_block_elim import TetraBasis
from tetra_block_elim import invariant_dimension
from tetra_orbit_chain import batch_deletions
from tetra_orbit_chain import build_delete_trial
from tetra_orbit_chain import build_demote_trial
from tetra_orbit_chain import extract_orbits
from tetra_orbit_chain import jacobi_coeffs
from tetra_orbit_chain import score_move_vector
from tetra_orbit_chain import super_orbit_types
from tetra_orbit_chain import vertex_partition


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


class GPUTetraBasis(TetraBasis):
    """Real analytic 3D Dubiner basis with vectorized batched Jacobi recurrences on GPU."""

    def __init__(self, degree, device):
        super().__init__("tetra", degree)
        self.device = device
        n = self.deg
        h_a = np.zeros((n + 1, max(n, 1)), dtype=np.float64)
        h_b = np.zeros((n + 1, max(n, 1)), dtype=np.float64)
        h_c = np.zeros((n + 1, max(n, 1)), dtype=np.float64)
        s_a = np.zeros((n + 1, max(n, 1)), dtype=np.float64)
        s_b = np.zeros((n + 1, max(n, 1)), dtype=np.float64)
        s_c = np.zeros((n + 1, max(n, 1)), dtype=np.float64)
        for p in range(n + 1):
            for k in range(n - p):
                a, b, c = jacobi_coeffs(2 * p + 1, k)
                h_a[p, k] = a
                h_b[p, k] = b
                h_c[p, k] = c
        for s in range(n + 1):
            for k in range(n - s):
                a, b, c = jacobi_coeffs(2 * s + 2, k)
                s_a[s, k] = a
                s_b[s, k] = b
                s_c[s, k] = c
        self.h_a = torch.tensor(h_a, dtype=torch.float64, device=device)
        self.h_b = torch.tensor(h_b, dtype=torch.float64, device=device)
        self.h_c = torch.tensor(h_c, dtype=torch.float64, device=device)
        self.s_a = torch.tensor(s_a, dtype=torch.float64, device=device)
        self.s_b = torch.tensor(s_b, dtype=torch.float64, device=device)
        self.s_c = torch.tensor(s_c, dtype=torch.float64, device=device)
        idx_arr = np.asarray(self.idx, dtype=np.int64)
        self.p_all = torch.tensor(idx_arr[:, 0], dtype=torch.long, device=device)
        self.q_all = torch.tensor(idx_arr[:, 1], dtype=torch.long, device=device)
        self.r_all = torch.tensor(idx_arr[:, 2], dtype=torch.long, device=device)
        self.s_all = self.p_all + self.q_all
        self.norm_t = torch.tensor(self.norm, dtype=torch.float64, device=device)
        self.degrees_np = np.sum(idx_arr, axis=1)

    @torch.no_grad()
    def _recurrences_val(self, pts_t):
        """Compute batched Q, H, S recurrence tables on GPU for values only."""
        n = self.deg
        dev = self.device
        x = pts_t[:, 0]
        y = pts_t[:, 1]
        z = pts_t[:, 2]
        npts = x.numel()
        v = 1.0 - y - z
        v2 = v * v
        ew = 2.0 * x - v
        Q = torch.empty((n + 1, npts), dtype=torch.float64, device=dev)
        Q[0].fill_(1.0)
        if n >= 1:
            Q[1].copy_(ew)
        for p in range(1, n):
            c1 = (2 * p + 1) / float(p + 1)
            c2 = p / float(p + 1)
            Q[p + 1] = c1 * ew * Q[p] - c2 * v2 * Q[p - 1]

        zeta = 2.0 * z - 1.0
        S = torch.empty((n + 1, n + 1, npts), dtype=torch.float64, device=dev)
        S[:, 0, :].fill_(1.0)
        for k in range(n):
            ms = n - k
            a_v = self.s_a[:ms, k].unsqueeze(1)
            b_v = self.s_b[:ms, k].unsqueeze(1)
            nxt = (a_v * zeta.unsqueeze(0) + b_v) * S[:ms, k, :]
            if k > 0:
                c_v = self.s_c[:ms, k].unsqueeze(1)
                nxt = nxt - c_v * S[:ms, k - 1, :]
            S[:ms, k + 1, :] = nxt

        w2 = 1.0 - z
        w2_sq = w2 * w2
        ew2 = 2.0 * y - w2
        H = torch.empty((n + 1, n + 1, npts), dtype=torch.float64, device=dev)
        H[:, 0, :].fill_(1.0)
        for k in range(n):
            mp = n - k
            a_v = self.h_a[:mp, k].unsqueeze(1)
            b_v = self.h_b[:mp, k].unsqueeze(1)
            nxt = (a_v * ew2.unsqueeze(0) + b_v * w2.unsqueeze(0)) * H[:mp, k, :]
            if k > 0:
                c_v = self.h_c[:mp, k].unsqueeze(1)
                nxt = nxt - c_v * w2_sq.unsqueeze(0) * H[:mp, k - 1, :]
            H[:mp, k + 1, :] = nxt
        return Q, H, S

    @torch.no_grad()
    def _recurrences_grad(self, pts_t):
        """Compute batched Q, H, S recurrence tables and analytic derivatives on GPU."""
        n = self.deg
        dev = self.device
        x = pts_t[:, 0]
        y = pts_t[:, 1]
        z = pts_t[:, 2]
        npts = x.numel()
        v = 1.0 - y - z
        v2 = v * v
        ew = 2.0 * x - v
        Q = torch.empty((n + 1, npts), dtype=torch.float64, device=dev)
        dQx = torch.empty((n + 1, npts), dtype=torch.float64, device=dev)
        dQyz = torch.empty((n + 1, npts), dtype=torch.float64, device=dev)
        Q[0].fill_(1.0)
        dQx[0].fill_(0.0)
        dQyz[0].fill_(0.0)
        if n >= 1:
            Q[1].copy_(ew)
            dQx[1].fill_(2.0)
            dQyz[1].fill_(1.0)
        for p in range(1, n):
            c1 = (2 * p + 1) / float(p + 1)
            c2 = p / float(p + 1)
            qp = Q[p]
            qm = Q[p - 1]
            Q[p + 1] = c1 * ew * qp - c2 * v2 * qm
            dQx[p + 1] = c1 * (2.0 * qp + ew * dQx[p]) - c2 * v2 * dQx[p - 1]
            dQyz[p + 1] = c1 * (qp + ew * dQyz[p]) - c2 * (-2.0 * v * qm + v2 * dQyz[p - 1])

        zeta = 2.0 * z - 1.0
        S = torch.empty((n + 1, n + 1, npts), dtype=torch.float64, device=dev)
        dS = torch.empty((n + 1, n + 1, npts), dtype=torch.float64, device=dev)
        S[:, 0, :].fill_(1.0)
        dS[:, 0, :].fill_(0.0)
        for k in range(n):
            ms = n - k
            a_v = self.s_a[:ms, k].unsqueeze(1)
            b_v = self.s_b[:ms, k].unsqueeze(1)
            lin = a_v * zeta.unsqueeze(0) + b_v
            sk = S[:ms, k, :]
            nxt = lin * sk
            dnxt = 2.0 * a_v * sk + lin * dS[:ms, k, :]
            if k > 0:
                c_v = self.s_c[:ms, k].unsqueeze(1)
                nxt = nxt - c_v * S[:ms, k - 1, :]
                dnxt = dnxt - c_v * dS[:ms, k - 1, :]
            S[:ms, k + 1, :] = nxt
            dS[:ms, k + 1, :] = dnxt

        w2 = 1.0 - z
        w2_sq = w2 * w2
        ew2 = 2.0 * y - w2
        H = torch.empty((n + 1, n + 1, npts), dtype=torch.float64, device=dev)
        dHy = torch.empty((n + 1, n + 1, npts), dtype=torch.float64, device=dev)
        dHz = torch.empty((n + 1, n + 1, npts), dtype=torch.float64, device=dev)
        H[:, 0, :].fill_(1.0)
        dHy[:, 0, :].fill_(0.0)
        dHz[:, 0, :].fill_(0.0)
        for k in range(n):
            mp = n - k
            a_v = self.h_a[:mp, k].unsqueeze(1)
            b_v = self.h_b[:mp, k].unsqueeze(1)
            lin = a_v * ew2.unsqueeze(0) + b_v * w2.unsqueeze(0)
            hk = H[:mp, k, :]
            nxt = lin * hk
            ny = 2.0 * a_v * hk + lin * dHy[:mp, k, :]
            nz = (a_v - b_v) * hk + lin * dHz[:mp, k, :]
            if k > 0:
                c_v = self.h_c[:mp, k].unsqueeze(1)
                hm = H[:mp, k - 1, :]
                nxt = nxt - c_v * w2_sq.unsqueeze(0) * hm
                ny = ny - c_v * w2_sq.unsqueeze(0) * dHy[:mp, k - 1, :]
                nz = nz - c_v * (-2.0 * w2.unsqueeze(0) * hm + w2_sq.unsqueeze(0) * dHz[:mp, k - 1, :])
            H[:mp, k + 1, :] = nxt
            dHy[:mp, k + 1, :] = ny
            dHz[:mp, k + 1, :] = nz
        return Q, dQx, dQyz, H, dHy, dHz, S, dS

    @torch.no_grad()
    def values_layer_t(self, pts_t, p_d, q_d, s_d, r_d, norm_d):
        """Return normalized Dubiner values for one total-degree layer on GPU."""
        Q, H, S = self._recurrences_val(pts_t)
        return (Q[p_d] * H[p_d, q_d] * S[s_d, r_d]).T * norm_d.unsqueeze(0)


@torch.no_grad()
def build_invariant_blocks_gpu(group, basis, seed):
    """Build block-diagonal G-invariant projection blocks on GPU by total degree."""
    deg = basis.deg
    dev = basis.device
    rng = np.random.default_rng(seed)
    cumulative = [int(invariant_dimension(group, n)) for n in range(deg + 1)]
    layer_sizes = np.diff(cumulative, prepend=0)
    bary = rng.dirichlet(np.full(4, 0.65), int(3 * max(layer_sizes) + 20))
    n_samp = len(bary)
    inv_g = 1.0 / len(group)
    # Precompute Q, H, S for each group image on GPU (fast batched evaluation).
    tables = []
    for perm in group:
        pts_t = torch.tensor(bary[:, perm[1:]], dtype=torch.float64, device=dev)
        tables.append(basis._recurrences_val(pts_t))
    blocks = []
    offset = 0
    for d, size in enumerate(layer_sizes):
        size = int(size)
        if size == 0:
            continue
        idx = np.nonzero(basis.degrees_np == d)[0]
        p_d = basis.p_all[idx]
        q_d = basis.q_all[idx]
        s_d = basis.s_all[idx]
        r_d = basis.r_all[idx]
        norm_d = basis.norm_t[idx]
        samp_d = torch.zeros((n_samp, len(idx)), dtype=torch.float64, device=dev)
        for Q, H, S in tables:
            samp_d.add_((Q[p_d] * H[p_d, q_d] * S[s_d, r_d]).T, alpha=inv_g)
        samp_d.mul_(norm_d.unsqueeze(0))
        _, s_vals, vh_t = torch.linalg.svd(samp_d, full_matrices=False)
        if float(s_vals[size - 1].item()) < 1e-10 * float(s_vals[0].item()):
            raise RuntimeError(f"rank deficiency in degree {d}")
        block_t = vh_t[:size, :].T.contiguous()
        err_t = torch.linalg.norm(samp_d - (samp_d @ block_t) @ block_t.T)
        if float(err_t.item()) > 1e-9 * float(torch.linalg.norm(samp_d).item()):
            raise RuntimeError(f"incomplete invariant basis in degree {d}")
        block = block_t.cpu().numpy()
        block_norm_t = (norm_d.unsqueeze(1) * block_t).contiguous()
        blocks.append((idx, p_d, q_d, s_d, r_d, offset, offset + size, block, block_norm_t))
        offset += size
    return blocks, offset


class GPUOrbitProblem(se.SymProb):
    """SymProb with fused GPU Dubiner evaluation, layer projection, and vectorized Duffy map."""

    def __init__(self, basis, blocks, inv_dim):
        self.D = basis
        self.device = basis.device
        self.U = None
        self.blocks = blocks
        self.M = inv_dim
        t_inv = np.zeros(inv_dim, dtype=np.float64)
        for idx, _pd, _qd, _sd, _rd, c0, c1, block, _bn in blocks:
            t_inv[c0:c1] = basis.T[idx] @ block
        self.T = t_inv
        self.T_t = torch.tensor(t_inv, dtype=torch.float64, device=self.device)

    @torch.no_grad()
    def res_t(self, x_np):
        """Return invariant moment residual vector as a GPU float64 tensor."""
        pts, _ = self.points(x_np)
        w = x_np[self.off[-1]:]
        pts_t = torch.tensor(pts, dtype=torch.float64, device=self.device)
        ws_t = torch.tensor(w * self.size, dtype=torch.float64, device=self.device)
        Q, H, S = self.D._recurrences_val(pts_t)
        out = torch.empty(self.M, dtype=torch.float64, device=self.device)
        for _idx, p_d, q_d, s_d, r_d, c0, c1, _blk, bn_t in self.blocks:
            raw_d = Q[p_d] * H[p_d, q_d] * S[s_d, r_d]
            r_d_vec = raw_d @ ws_t
            out[c0:c1] = r_d_vec @ bn_t
        return out - self.T_t

    def res(self, x):
        return self.res_t(x).cpu().numpy()

    @torch.no_grad()
    def jac_t(self, x_np):
        """Return invariant moment Jacobian (M, nvar) as a GPU float64 tensor."""
        dev = self.device
        pts, j_list = self.points(x_np)
        w = x_np[self.off[-1]:]
        n_orb = self.n
        nq = int(self.off[-1])
        pts_t = torch.tensor(pts, dtype=torch.float64, device=dev)
        size_t = torch.tensor(self.size, dtype=torch.float64, device=dev)
        sw_t = torch.tensor(self.size * w, dtype=torch.float64, device=dev)
        Q, dQx, dQyz, H, dHy, dHz, S, dS = self.D._recurrences_grad(pts_t)

        vals_inv = torch.empty((n_orb, self.M), dtype=torch.float64, device=dev)
        dvx_inv = torch.empty((n_orb, self.M), dtype=torch.float64, device=dev)
        dvy_inv = torch.empty((n_orb, self.M), dtype=torch.float64, device=dev)
        dvz_inv = torch.empty((n_orb, self.M), dtype=torch.float64, device=dev)
        for _idx, p_d, q_d, s_d, r_d, c0, c1, _blk, bn_t in self.blocks:
            qp = Q[p_d]
            qpx = dQx[p_d]
            qpyz = dQyz[p_d]
            hq = H[p_d, q_d]
            hy = dHy[p_d, q_d]
            hz = dHz[p_d, q_d]
            sm = S[s_d, r_d]
            dsm = dS[s_d, r_d]
            b0 = qp * hq
            vals_inv[:, c0:c1] = (b0 * sm).T @ bn_t
            dvx_inv[:, c0:c1] = (qpx * hq * sm).T @ bn_t
            dvy_inv[:, c0:c1] = ((qpyz * hq + qp * hy) * sm).T @ bn_t
            dvz_inv[:, c0:c1] = ((qpyz * hq + qp * hz) * sm + b0 * dsm).T @ bn_t

        jac_trans = torch.empty((nq + n_orb, self.M), dtype=torch.float64, device=dev)
        jac_trans[nq:, :] = vals_inv * size_t.unsqueeze(1)
        if nq > 0:
            # Vectorize Duffy Jacobian contraction across all orbits in one batched matmul.
            j_pad = np.zeros((n_orb, 3, 3), dtype=np.float64)
            active_rows = []
            for t in range(n_orb):
                e_t = self.ob[t].e
                if e_t > 0:
                    j_pad[t, :, :e_t] = j_list[t]
                    for c_i in range(e_t):
                        active_rows.append(3 * t + c_i)
            j_pad_t = torch.tensor(j_pad, dtype=torch.float64, device=dev)
            dv_all = torch.stack((dvx_inv, dvy_inv, dvz_inv), dim=1)
            # (n_orb, 3, 3)^T @ (n_orb, 3, M) -> (n_orb, 3, M)
            dq_all = torch.bmm(j_pad_t.transpose(1, 2), dv_all)
            dq_all.mul_(sw_t.view(n_orb, 1, 1))
            act_idx = torch.tensor(active_rows, dtype=torch.long, device=dev)
            jac_trans[:nq, :] = dq_all.reshape(3 * n_orb, self.M)[act_idx]
        return jac_trans.T.contiguous()

    def jac(self, x):
        return self.jac_t(x).cpu().numpy()


@torch.no_grad()
def solve_lm_scaled_gpu(
    prob,
    x0,
    max_iter,
    tol=1e-26,
    scaled=True,
    stag_win=12,
    stag_gain=0.05,
    margin=0.0,
):
    """GPU column-scaled projected Levenberg-Marquardt with stagnation stop."""
    dev = prob.device
    lo, hi = prob.bounds()
    if margin:
        lo[:prob.off[-1]] = margin
        hi[:prob.off[-1]] = 1.0 - margin
    x = np.clip(x0.copy(), lo, hi)
    r_t = prob.res_t(x)
    c = 0.5 * float(torch.dot(r_t, r_t).item())
    mu = 1e-3
    m = prob.M
    history = [c]
    for _ in range(max_iter):
        if c < tol:
            break
        j_t = prob.jac_t(x)
        g_np = (j_t.T @ r_t).cpu().numpy()
        free = ~(((x <= lo + 1e-13) & (g_np > 0)) | ((x >= hi - 1e-13) & (g_np < 0)))
        free_idx = np.nonzero(free)[0]
        if free_idx.size == 0:
            break
        free_idx_t = torch.tensor(free_idx, dtype=torch.long, device=dev)
        jf = j_t[:, free_idx_t]
        if scaled:
            col_norm = torch.linalg.norm(jf, dim=0)
            col_scale = 1.0 / torch.clamp(col_norm, min=1e-12)
            jfs = jf * col_scale.unsqueeze(0)
        else:
            col_scale = None
            jfs = jf
        wide = jfs.shape[1] >= m
        if wide:
            a0 = jfs @ jfs.T
            rhs = -r_t
        else:
            a0 = jfs.T @ jfs
            rhs = -(jfs.T @ r_t)
        k = a0.shape[0]
        t0 = float(a0.diagonal().sum().item()) / k + 1e-30
        ok = False
        for _ in range(14):
            a_reg = a0.clone()
            a_reg.diagonal().add_(mu * t0)
            L, info = torch.linalg.cholesky_ex(a_reg, upper=False)
            if int(info.item()) != 0:
                mu *= 10.0
                continue
            step_t = torch.cholesky_solve(rhs.unsqueeze(1), L, upper=False).squeeze(1)
            if wide:
                step_t = jfs.T @ step_t
            if scaled:
                step_t = step_t * col_scale
            step_np = step_t.cpu().numpy()
            if not np.all(np.isfinite(step_np)):
                mu *= 10.0
                continue
            xn = x.copy()
            xn[free_idx] += step_np
            xn = np.clip(xn, lo, hi)
            rn_t = prob.res_t(xn)
            cn = 0.5 * float(torch.dot(rn_t, rn_t).item())
            if math.isfinite(cn) and cn < c:
                x = xn
                r_t = rn_t
                c = cn
                mu = max(mu / 4.0, 1e-15)
                ok = True
                break
            mu *= 4.0
        if not ok:
            break
        history.append(c)
        if stag_win > 0 and len(history) > stag_win and c > 1e-18:
            prev = history[-1 - stag_win]
            if (prev - c) < stag_gain * prev:
                break
    return x, c


@torch.no_grad()
def compute_nullspace_gpu(prob, x):
    """Return scaling vector and orthonormal nullspace basis of scaled Jacobian on GPU."""
    dev = prob.device
    nq = int(prob.off[-1])
    scale = np.r_[np.maximum(np.minimum(x[:nq], 1.0 - x[:nq]), 0.02), np.maximum(x[nq:], 1e-12)]
    scale_t = torch.tensor(scale, dtype=torch.float64, device=dev)
    j_scaled = prob.jac_t(x) * scale_t.unsqueeze(0)
    m_rows, n_cols = j_scaled.shape
    if n_cols <= m_rows:
        return scale, np.zeros((n_cols, 0), dtype=np.float64)
    # Fast path: complete QR of J^T when J has full row rank.
    q_t, r_t = torch.linalg.qr(j_scaled.T, mode="complete")
    r_diag = torch.abs(r_t.diagonal())
    r_max = float(r_diag.max().item()) if r_diag.numel() > 0 else 0.0
    r_min = float(r_diag.min().item()) if r_diag.numel() > 0 else 0.0
    if r_max > 0.0 and r_min > r_max * 1e-10:
        null = q_t[:, m_rows:].cpu().numpy()
        return scale, null
    # Rank-deficient fallback: exact full SVD on GPU.
    _, s_t, vh_t = torch.linalg.svd(j_scaled, full_matrices=True)
    rank = int(torch.count_nonzero(s_t > s_t[0] * 1e-10).item())
    null = vh_t[rank:, :].T.contiguous().cpu().numpy()
    return scale, null


def rank_candidates_gpu(group, prob, orbits, x, supers, order_mode, rng, jitter=0.0):
    """Rank deletion and demotion moves using GPU nullspace extraction."""
    dof = len(x) - prob.M
    nq = int(prob.off[-1])
    moves = []
    if order_mode == "random":
        for i, (ob, _, _) in enumerate(orbits):
            if ob.e + 1 <= dof:
                moves.append((float(rng.random()), "del", i, ob.size, ob.e + 1, 0.0, None))
        moves.sort(key=lambda item: item[0])
        return moves

    scale, null = compute_nullspace_gpu(prob, x)
    if null.shape[1] == 0:
        return moves
    for i, (ob, _, _) in enumerate(orbits):
        dof_cost = ob.e + 1
        if dof_cost > dof:
            continue
        axis = null[nq + i]
        freedom = float(axis @ axis)
        if freedom <= 1e-14:
            continue
        move = -(null @ axis) / freedom
        sc, trial_x = score_move_vector(x, move, scale, nq, ignore_idx=nq + i)
        if order_mode == "linear":
            key = sc
        else:
            eff = ob.size / float(dof_cost)
            key = sc / eff
        if jitter > 0:
            key *= float(np.exp(jitter * rng.normal()))
        moves.append((key, "del", i, ob.size, dof_cost, sc, trial_x))

    if order_mode in ("yield", "demote-first"):
        pts, j_list = prob.points(x)
        has_centroid = any(ob.size == 1 for ob, _, _ in orbits)
        db_dp = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        for i, (ob, _q, _wt) in enumerate(orbits):
            if ob.e == 0:
                continue
            part = vertex_partition(ob.H)
            b = se.bary(pts[i:i + 1])[0]
            db_dq = db_dp @ j_list[i]
            s0 = int(prob.off[i])
            s1 = int(prob.off[i + 1])
            q_scale = scale[s0:s1]
            null_qi = null[s0:s1, :]
            for t_part, t_ob, c_mat in supers.get(part, []):
                if t_ob.size == 1 and has_centroid:
                    continue
                dof_cost = (ob.e + 1) - (t_ob.e + 1)
                if dof_cost > dof:
                    continue
                rhs = -(c_mat @ b)
                a_qi = (c_mat @ db_dq) * q_scale[None, :]
                a_null = a_qi @ null_qi
                gram = a_null @ a_null.T
                if np.linalg.cond(gram) > 1e12:
                    continue
                try:
                    u = a_null.T @ np.linalg.solve(gram, rhs)
                except np.linalg.LinAlgError:
                    continue
                move = null @ u
                sc, trial_x = score_move_vector(x, move, scale, nq)
                nodes_saved = ob.size - t_ob.size
                eff = nodes_saved / max(float(dof_cost), 0.5)
                key = sc / eff
                if order_mode == "demote-first":
                    key *= 0.5
                if jitter > 0:
                    key *= float(np.exp(jitter * rng.normal()))
                moves.append((key, "dem", i, nodes_saved, dof_cost, sc, (t_part, t_ob, trial_x)))

    moves.sort(key=lambda item: item[0])
    return moves


@torch.no_grad()
def orbit_l2_minimize_gpu(prob, orbits, max_iter=40):
    """GPU orbit-space L2 weight minimization under the invariant moment equations."""
    dev = prob.device
    x = prob.setup(orbits)
    nq = int(prob.off[-1])
    sizes = prob.size
    lo, hi = prob.bounds()
    pts0, _ = prob.points(x)
    min_bary0 = float(se.bary(pts0).min())

    def obj(z):
        w = z[nq:]
        return float(np.sum(sizes * (w ** 2)))

    f0 = obj(x)
    for _ in range(max_iter):
        j_t = prob.jac_t(x)
        if j_t.shape[1] <= j_t.shape[0]:
            break
        q_t, r_t = torch.linalg.qr(j_t.T, mode="reduced")
        grad = np.zeros_like(x)
        grad[nq:] = 2.0 * sizes * x[nq:]
        grad_t = torch.tensor(grad, dtype=torch.float64, device=dev)
        dir_t = q_t @ (q_t.T @ grad_t) - grad_t
        gnorm = float(torch.linalg.norm(dir_t).item())
        if gnorm < 1e-15:
            break
        direction = (dir_t / gnorm).cpu().numpy()
        improved = False
        cur_f = obj(x)
        r_tr = r_t.T.contiguous()
        for step in np.geomspace(0.05, 1e-6, num=16):
            trial = x + step * direction
            for _ in range(6):
                if not np.all((lo <= trial) & (trial <= hi)):
                    break
                res_t = prob.res_t(trial)
                if float(torch.abs(res_t).max().item()) < 1e-14:
                    if trial[nq:].min() <= 0:
                        break
                    pts_t, _ = prob.points(trial)
                    if float(se.bary(pts_t).min()) < min(min_bary0, 1e-7) - 1e-12:
                        break
                    if obj(trial) < cur_f:
                        x = trial
                        improved = True
                    break
                try:
                    y_t = torch.linalg.solve_triangular(r_tr, res_t.unsqueeze(1), upper=False)
                    corr = (q_t @ y_t).squeeze(1).cpu().numpy()
                except RuntimeError:
                    break
                if not np.all(np.isfinite(corr)):
                    break
                trial = trial - corr
            if improved:
                break
        if not improved:
            break
    print(f"orbit L2 sum(w^2): {f0:.10g} -> {obj(x):.10g}", flush=True)
    return extract_orbits(prob, x)


@torch.no_grad()
def monomial_error_tetra_gpu(degree, pts, wts, device):
    """Exact max monomial error per volume (vol = 1/6) on the reference tetrahedron on GPU."""
    p_t = torch.tensor(pts, dtype=torch.float64, device=device)
    w_t = torch.tensor(wts, dtype=torch.float64, device=device)
    count = p_t.shape[0]
    xp = torch.ones((degree + 1, count), dtype=torch.float64, device=device)
    yp = torch.ones((degree + 1, count), dtype=torch.float64, device=device)
    zp = torch.ones((degree + 1, count), dtype=torch.float64, device=device)
    x = p_t[:, 0]
    y = p_t[:, 1]
    z = p_t[:, 2]
    for k in range(1, degree + 1):
        xp[k] = xp[k - 1] * x
        yp[k] = yp[k - 1] * y
        zp[k] = zp[k - 1] * z
    pairs = [(a, b) for a in range(degree + 1) for b in range(degree + 1 - a)]
    pa = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
    pb = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
    XYw = (xp[pa] * yp[pb]) * w_t.unsqueeze(0)
    T = XYw @ zp.T
    # Build exact integral table a! b! c! / (a + b + c + 3)! in float64.
    fac = [math.factorial(k) for k in range(degree + 4)]
    exact = np.zeros((len(pairs), degree + 1), dtype=np.float64)
    mask = np.zeros((len(pairs), degree + 1), dtype=bool)
    for row_i, (a, b) in enumerate(pairs):
        fa_fb = fac[a] * fac[b]
        for c in range(degree + 1 - a - b):
            exact[row_i, c] = (fa_fb * fac[c]) / fac[a + b + c + 3]
            mask[row_i, c] = True
    exact_t = torch.tensor(exact, dtype=torch.float64, device=device)
    mask_t = torch.tensor(mask, dtype=torch.bool, device=device)
    err = torch.where(mask_t, torch.abs(T - exact_t) * 6.0, torch.zeros_like(T))
    return float(err.max().item())


def validate_and_expand_gpu(group, prob, x, degree):
    """Expand orbit vector x to full rule and verify PI + GPU monomial error."""
    w = x[prob.off[-1]:]
    if w.min() <= 0:
        return None
    pts, wts = se.expand(group, prob, x)
    b = se.bary(pts)
    if float(b.min()) < -1e-14:
        return None
    b = np.maximum(b, 0.0)
    b /= b.sum(axis=1, keepdims=True)
    pts = b[:, 1:]
    err = monomial_error_tetra_gpu(degree, pts, wts, prob.device)
    if err >= 1e-11:
        return None
    return pts, wts, float(err), float(b.min()), float(wts.min())


def write_atlas_json(path, degree, pts, wts, err, group_name, seed, cmd, start_str, steps_log):
    """Write a complete Atlas JSON rule file for a tetrahedron PI rule."""
    n_pts = len(wts)
    rule_id = f"CA-T3-{degree:02d}-{n_pts}-PI-MPC"
    record = {
        "id": rule_id,
        "family": "minimal_pointcount_for_degree_n_PI",
        "domain": "tetra",
        "dimension": 3,
        "degree": degree,
        "points": n_pts,
        "quality": "PI",
        "origin": "found",
        "method": (
            f"GPU FP64 {group_name.upper()}-symmetric chained orbit elimination and demotion "
            f"from {Path(start_str).name} ({len(steps_log)} accepted steps)"
        ),
        "author": "Antigravity (AI-assisted)",
        "reproduce": {
            "script": "code_gpu/tetra_orbit_chain_gpu.py",
            "seed": int(seed),
            "command": cmd,
        },
        "status": "proven",
        "residual_reported": float(err),
        "nodes": [[float(p[0]), float(p[1]), float(p[2])] for p in pts],
        "weights": [float(w) for w in wts],
    }
    path.write_text(dumps_rule(record).rstrip("\n") + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("start", type=Path)
    parser.add_argument("--group", choices=["s4", "a4", "s3", "c3"], default="s4")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--batch", type=int, default=1, help="Try joint orbit deletions before single moves")
    parser.add_argument("--tries", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--seconds", type=float, default=1200.0)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--jitter", type=float, default=0.0, help="Log-normal jitter on candidate ranking")
    parser.add_argument("--order", choices=["yield", "linear", "demote-first", "random"], default="yield")
    parser.add_argument("--unscaled", action="store_true", help="Disable column scaling in LM")
    parser.add_argument("--no-stag", action="store_true", help="Disable stagnation stop")
    parser.add_argument("--no-lin-init", action="store_true", help="Disable linearized nullspace start")
    parser.add_argument("--l2", action="store_true", help="Run GPU orbit-space L2 minimisation at end")
    parser.add_argument("--l2-iter", type=int, default=40, help="Maximum orbit L2 iterations")
    parser.add_argument("--prune-start", type=float, default=0.0, help="Remove tiny starting weights before polish")
    parser.add_argument("--pull-inside", type=float, default=0.0, help="Duffy margin before L2 refinement")
    parser.add_argument("--write-atlas-json", action="store_true", help="Also write an Atlas rule JSON for final result")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device: auto, cuda, or cpu")
    args = parser.parse_args()
    if not 0 <= args.pull_inside < 0.5 or (args.pull_inside and not args.l2):
        parser.error("--pull-inside requires --l2 and a margin in [0, 0.5)")
    if args.prune_start and (args.prune_start < 0 or args.max_steps != 0 or not args.pull_inside):
        parser.error("--prune-start requires a positive cutoff, --max-steps 0 and --pull-inside")
    if args.batch < 1 or (args.batch > 1 and (args.no_lin_init or args.order == "random" or args.noise)):
        parser.error("--batch needs a positive count and deterministic linear initialization without noise")
    if args.l2_iter < 1:
        parser.error("--l2-iter must be positive")

    device = resolve_device(args.device)
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    if args.start.suffix == ".npy":
        arr = np.load(args.start)
        nodes = arr[:, :3]
        weights = arr[:, 3]
    else:
        rule = unpack_rule(json.loads(args.start.read_text()))
        nodes = np.asarray(rule["nodes"], dtype=float)
        weights = np.asarray(rule["weights"], dtype=float)

    if args.prune_start:
        keep = weights > args.prune_start
        if not np.any(keep):
            parser.error("pruning would remove every node")
        print(f"pruned {np.count_nonzero(~keep)} starting nodes", flush=True)
        nodes = nodes[keep]
        weights = weights[keep]

    group = se.make_group(se.GENS[args.group])
    _, supers = super_orbit_types(group)
    basis = GPUTetraBasis(args.degree, device)
    blocks, inv_dim = build_invariant_blocks_gpu(group, basis, args.seed)
    prob = GPUOrbitProblem(basis, blocks, inv_dim)
    orbits = se.decompose(group, nodes, weights)
    x = prob.setup(orbits)
    start_res = float(torch.abs(prob.res_t(x)).max().item())
    print(
        f"start ({dev_name}): N={len(weights)} orbits={len(orbits)} eq={prob.M} unk={len(x)} "
        f"dof={len(x) - prob.M} res={start_res:.3g} setup={perf_counter() - t0:.2f}s",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    steps_log = []
    best_orbits = orbits
    cmd_str = shlex.join(["python", *sys.argv])

    for step_idx in range(1, args.max_steps + 1):
        if perf_counter() - t0 >= args.seconds:
            print(f"time budget {args.seconds:.0f}s reached at step {step_idx}", flush=True)
            break
        x = prob.setup(orbits)
        dof = len(x) - prob.M
        if dof <= 0:
            print("no remaining degrees of freedom", flush=True)
            break
        t_rank = perf_counter()
        moves = rank_candidates_gpu(group, prob, orbits, x, supers, args.order, rng, jitter=args.jitter)
        if args.batch > 1:
            moves = batch_deletions(moves, x, int(prob.off[-1]), dof, args.batch) + moves
        if not moves:
            print("no feasible moves left", flush=True)
            break
        top_preview = [(m[1], m[2], m[3], m[4], round(m[5], 3)) for m in moves[:6]]
        print(
            f"step {step_idx}: N={int(prob.size.sum())} dof={dof} rank_dt={perf_counter() - t_rank:.2f}s "
            f"top={top_preview}",
            flush=True,
        )

        accepted = False
        for attempt, (_key, kind, idx, nodes_saved, dof_cost, raw_score, extra) in enumerate(moves[:args.tries], 1):
            if perf_counter() - t0 >= args.seconds:
                break
            prob.setup(orbits)
            if kind == "batch":
                dropped = set(idx)
                trial = [orb for i, orb in enumerate(extract_orbits(prob, extra)) if i not in dropped]
            elif kind == "del":
                trial = build_delete_trial(
                    group, prob, orbits, x, idx, extra, rng, args.noise,
                    use_lin_init=not args.no_lin_init,
                )
            else:
                t_part, t_ob, trial_x = extra
                trial = build_demote_trial(
                    prob, orbits, x, idx, t_part, t_ob, trial_x, rng, args.noise,
                    use_lin_init=not args.no_lin_init,
                )
            xt = prob.setup(trial)
            t_solve = perf_counter()
            xs, cost = solve_lm_scaled_gpu(
                prob, xt, args.iterations,
                scaled=not args.unscaled,
                stag_win=0 if args.no_stag else 12,
            )
            if 1e-24 <= cost < 1e-10:
                xs, cost = solve_lm_scaled_gpu(
                    prob, xs, args.iterations,
                    scaled=not args.unscaled,
                    stag_win=0,
                )
            dt = perf_counter() - t_solve
            print(
                f"  try {attempt} {kind} orb={idx} -{nodes_saved}n (-{dof_cost}dof) "
                f"sc={raw_score:.3f} cost={cost:.4g} dt={dt:.2f}s",
                flush=True,
            )
            if cost >= 1e-24:
                continue
            ws = xs[prob.off[-1]:]
            if ws.min() <= 1e-14 * ws.max():
                live = [t for t in range(prob.n) if ws[t] > 1e-14 * ws.max()]
                pruned = [(prob.ob[t], xs[prob.off[t]:prob.off[t + 1]].copy(), float(ws[t])) for t in live]
                xt2 = prob.setup(pruned)
                xs, cost = solve_lm_scaled_gpu(prob, xt2, 40, scaled=not args.unscaled, stag_win=0)
                if cost >= 1e-24:
                    continue
            valid = validate_and_expand_gpu(group, prob, xs, args.degree)
            if valid is None:
                continue
            pts, wts, err, min_bary, min_w = valid
            orbits = extract_orbits(prob, xs)
            best_orbits = orbits
            steps_log.append({
                "step": step_idx,
                "attempt": attempt,
                "kind": kind,
                "orbit": idx if kind == "batch" else int(idx),
                "nodes_saved": int(nodes_saved),
                "nodes_after": int(len(wts)),
                "cost": float(cost),
                "monomial_error": err,
                "min_bary": min_bary,
                "min_w": min_w,
                "elapsed": round(perf_counter() - t0, 2),
            })
            stem = args.out / f"tetra-d{args.degree}-n{len(wts)}-s{args.seed}"
            np.save(stem.with_suffix(".npy"), np.column_stack((pts, wts)))
            info = {
                "seed": args.seed,
                "group": args.group,
                "degree": args.degree,
                "nodes": int(len(wts)),
                "start": str(args.start),
                "command": cmd_str,
                "monomial_error": err,
                "min_bary": min_bary,
                "min_w": min_w,
                "steps": steps_log,
            }
            stem.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
            print(
                f"solution found: N={len(wts)} (saved {nodes_saved} via {kind}) "
                f"err={err:.3g} min_w={min_w:.3g} min_bary={min_bary:.3g} "
                f"elapsed={perf_counter() - t0:.1f}s",
                flush=True,
            )
            accepted = True
            break
        if not accepted:
            print(f"stalled at step {step_idx} with N={int(sum(o.size for o, _, _ in orbits))}", flush=True)
            break

    if args.l2 and (steps_log or args.max_steps == 0):
        x = prob.setup(best_orbits)
        if args.pull_inside:
            x, cost = solve_lm_scaled_gpu(prob, x, args.iterations, margin=args.pull_inside)
            print(f"interior polish cost={cost:.3g}", flush=True)
            if cost >= 1e-24:
                raise RuntimeError("interior polish failed to converge")
            best_orbits = extract_orbits(prob, x)
        best_orbits = orbit_l2_minimize_gpu(prob, best_orbits, max_iter=args.l2_iter)
        xs = prob.setup(best_orbits)
        valid = validate_and_expand_gpu(group, prob, xs, args.degree)
        if valid is not None:
            pts, wts, err, min_bary, min_w = valid
            stem = args.out / f"tetra-d{args.degree}-n{len(wts)}-s{args.seed}-l2"
            np.save(stem.with_suffix(".npy"), np.column_stack((pts, wts)))
            info = {
                "seed": args.seed,
                "group": args.group,
                "degree": args.degree,
                "nodes": int(len(wts)),
                "start": str(args.start),
                "command": cmd_str,
                "monomial_error": err,
                "min_bary": min_bary,
                "min_w": min_w,
                "l2_minimized": True,
                "steps": steps_log,
            }
            stem.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
            if args.write_atlas_json:
                atlas_path = args.out / f"CA-T3-{args.degree:02d}-{len(wts)}-PI-MPC.json"
                write_atlas_json(atlas_path, args.degree, pts, wts, err, args.group, args.seed, cmd_str, str(args.start), steps_log)
            print(f"l2 saved: {stem}.npy err={err:.3g} min_w={min_w:.3g} min_bary={min_bary:.3g}", flush=True)
        else:
            raise RuntimeError("L2 refinement failed numerical validation")
    elif args.write_atlas_json and steps_log:
        xs = prob.setup(best_orbits)
        valid = validate_and_expand_gpu(group, prob, xs, args.degree)
        if valid is not None:
            pts, wts, err, _mb, _mw = valid
            atlas_path = args.out / f"CA-T3-{args.degree:02d}-{len(wts)}-PI-MPC.json"
            write_atlas_json(atlas_path, args.degree, pts, wts, err, args.group, args.seed, cmd_str, str(args.start), steps_log)


if __name__ == "__main__":
    main()
