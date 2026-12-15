#!/usr/bin/env python3
"""GPU FP64 Td-orbit pruner for cube cubature rules.

Decomposes an existing Td (demi) cube rule into its exact orbit parameters
(24-orbits, 12-orbits, 4-orbits, 6-orbits, optional centre), prunes generic
24-orbits along ker(J) on CUDA (PyTorch FP64) at a target degree (either the
same degree to reduce point count, or degree - 1 to create an odd-degree Td
rule with many extra degrees of freedom), and polishes boundary margin with
nullspace inward pulling.

Example:
    python code_gpu/cube_td_prune_gpu.py --degree 71 \\
      --in rules/minimal_pointcount_for_degree_n_PI/cube/CA-C3-72-16845-PI-MPC.json \\
      --out /tmp/cube_td_71_{N}.json
"""

import argparse
import json
import math
import os
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
CODE_DIR = os.path.join(ROOT_DIR, "code")
for _p in (SCRIPT_DIR, CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cube_cheb_td import TD_MATS, expand_td  # noqa: E402
from cube_cheb_td_gpu import (  # noqa: E402
    CubeTdBasisGPU,
    _td_cholesky_gram,
    _to_t,
    pull_td_move_gpu,
    pull_td_nullspace_gpu,
    resolve_device,
    solve_td_plain_gpu,
)
from rule_io import dumps_rule, unpack_rule  # noqa: E402


def decompose_td_rule(nodes, weights, tol=1e-7):
    """Decompose a Td-symmetric cube rule into (xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)."""
    nodes = np.asarray(nodes, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n = len(nodes)
    tree = cKDTree(nodes)
    used = np.zeros(n, dtype=bool)

    xg, yg, zg, wg = [], [], [], []
    xa, zb, w12 = [], [], []
    t4, w4 = [], []
    t6, w6 = [], []
    hc = False
    wc = 0.0

    for i in range(n):
        if used[i]:
            continue
        p = nodes[i]
        imgs = np.array([m @ p for m in TD_MATS])
        dists, idxs = tree.query(imgs)
        if float(dists.max()) > tol:
            raise ValueError(f"node {i} does not form a closed Td orbit (max dist {dists.max():.2e})")
        uniq = sorted(set(int(k) for k in idxs))
        for k in uniq:
            used[k] = True
        w_avg = float(np.mean(weights[uniq]))
        sz = len(uniq)
        if sz == 1:
            if float(np.linalg.norm(p)) > tol:
                raise ValueError(f"unexpected 1-orbit away from origin: {p}")
            hc = True
            wc = w_avg
        elif sz == 4:
            # Find representative (t, t, t)
            cand = None
            for q in imgs:
                if abs(q[0] - q[1]) < tol and abs(q[1] - q[2]) < tol:
                    cand = float(np.mean(q))
                    break
            if cand is None:
                raise ValueError(f"could not canonicalize 4-orbit: {p}")
            t4.append(cand)
            w4.append(w_avg)
        elif sz == 6:
            # Find representative (0, 0, t) with t > 0
            cand = None
            for q in imgs:
                if abs(q[0]) < tol and abs(q[1]) < tol and q[2] > 0.0:
                    cand = float(q[2])
                    break
            if cand is None:
                raise ValueError(f"could not canonicalize 6-orbit: {p}")
            t6.append(cand)
            w6.append(w_avg)
        elif sz == 12:
            # Find representative (a, a, b)
            cand = None
            for q in imgs:
                if abs(q[0] - q[1]) < tol and q[0] >= 0.0:
                    cand = (0.5 * float(q[0] + q[1]), float(q[2]))
                    break
            if cand is None:
                for q in imgs:
                    if abs(q[0] - q[1]) < tol:
                        cand = (0.5 * float(q[0] + q[1]), float(q[2]))
                        break
            if cand is None:
                raise ValueError(f"could not canonicalize 12-orbit: {p}")
            xa.append(cand[0])
            zb.append(cand[1])
            w12.append(w_avg)
        elif sz == 24:
            # Pick canonical representative with lexicographically largest coordinates
            best_idx = max(range(len(imgs)), key=lambda j: (imgs[j][0], imgs[j][1], imgs[j][2]))
            q = imgs[best_idx]
            xg.append(float(q[0]))
            yg.append(float(q[1]))
            zg.append(float(q[2]))
            wg.append(w_avg)
        else:
            raise ValueError(f"unexpected Td orbit size {sz} for node {p}")

    out = (
        np.array(xg, dtype=np.float64),
        np.array(yg, dtype=np.float64),
        np.array(zg, dtype=np.float64),
        np.array(wg, dtype=np.float64),
        np.array(xa, dtype=np.float64),
        np.array(zb, dtype=np.float64),
        np.array(w12, dtype=np.float64),
        np.array(t4, dtype=np.float64),
        np.array(w4, dtype=np.float64),
        np.array(t6, dtype=np.float64),
        np.array(w6, dtype=np.float64),
        hc,
        wc,
    )
    nodes2, weights2 = expand_td(*out)
    if len(nodes2) != n:
        raise ValueError(f"expanded node count {len(nodes2)} != input {n}")
    d2, idx2 = tree.query(nodes2)
    if float(d2.max()) > 1e-6 or float(np.abs(weights2 - weights[idx2]).max()) > 1e-9:
        raise ValueError(f"roundtrip mismatch: pos={d2.max():.2e} w={np.abs(weights2 - weights[idx2]).max():.2e}")
    return out


@torch.no_grad()
def prune_td_interior_gpu(
    B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
    target_n, max_coord=1.0 - 1e-6, max_orbits=200, batch_size=4,
):
    """Eliminate generic 24-orbits via column-scaled linearized nullspace deletion + GPU LM."""
    dev = B.device
    np_ = xa.size
    n4 = t4.size
    n6 = t6.size
    nc = int(hc)

    def pack_np(xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_):
        parts = [xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_]
        if nc:
            parts.append(np.array([vc_]))
        return np.concatenate(parts)

    def eval_rJ(xg_, yg_, zg_, vg_, xa_, zb_, v12_, t4_, v4_, t6_, v6_, vc_):
        ng_ = xg_.size
        xg_t = _to_t(xg_, dev)
        yg_t = _to_t(yg_, dev)
        zg_t = _to_t(zg_, dev)
        vg_t = _to_t(vg_, dev)
        xa_t = _to_t(xa_, dev)
        zb_t = _to_t(zb_, dev)
        v12_t = _to_t(v12_, dev)
        t4_t = _to_t(t4_, dev)
        v4_t = _to_t(v4_, dev)
        t6_t = _to_t(t6_, dev)
        v6_t = _to_t(v6_, dev)
        U = 4 * ng_ + 3 * np_ + 2 * n4 + 2 * n6 + nc
        J = torch.empty((B.M, U), dtype=torch.float64, device=dev)
        r = -B.rhs.clone()
        o = 0
        if ng_:
            V, Vx, Vy, Vz = B.eval_gen_grad(xg_t, yg_t, zg_t)
            w24 = 24.0 * vg_t * vg_t
            r = r + V @ w24
            J[:, o:o + ng_] = Vx * w24.unsqueeze(0)
            o += ng_
            J[:, o:o + ng_] = Vy * w24.unsqueeze(0)
            o += ng_
            J[:, o:o + ng_] = Vz * w24.unsqueeze(0)
            o += ng_
            J[:, o:o + ng_] = V * (48.0 * vg_t).unsqueeze(0)
            o += ng_
        if np_:
            V, Va, Vb = B.eval_plane_grad(xa_t, zb_t)
            w12_ = 12.0 * v12_t * v12_t
            r = r + V @ w12_
            J[:, o:o + np_] = Va * w12_.unsqueeze(0)
            o += np_
            J[:, o:o + np_] = Vb * w12_.unsqueeze(0)
            o += np_
            J[:, o:o + np_] = V * (24.0 * v12_t).unsqueeze(0)
            o += np_
        if n4:
            V, Vt = B.eval_ax3_grad(t4_t)
            w4_ = 4.0 * v4_t * v4_t
            r = r + V @ w4_
            J[:, o:o + n4] = Vt * w4_.unsqueeze(0)
            o += n4
            J[:, o:o + n4] = V * (8.0 * v4_t).unsqueeze(0)
            o += n4
        if n6:
            V, Vt = B.eval_ax2_grad(t6_t)
            w6_ = 6.0 * v6_t * v6_t
            r = r + V @ w6_
            J[:, o:o + n6] = Vt * w6_.unsqueeze(0)
            o += n6
            J[:, o:o + n6] = V * (12.0 * v6_t).unsqueeze(0)
            o += n6
        if nc:
            vc_t = torch.tensor(vc_, dtype=torch.float64, device=dev)
            r = r + (vc_t * vc_t) * B.v_origin
            J[:, o] = (2.0 * vc_t) * B.v_origin
        return r, J

    vg = np.sqrt(np.maximum(wg, 1e-16))
    v12 = np.sqrt(np.maximum(w12, 1e-16))
    v4 = np.sqrt(np.maximum(w4, 1e-16))
    v6 = np.sqrt(np.maximum(w6, 1e-16))
    vc = math.sqrt(max(wc, 1e-16)) if nc else 0.0

    ng = xg.size
    N = 24 * ng + 12 * np_ + 4 * n4 + 6 * n6 + nc
    pruned_count = 0
    res_cur = 0.0

    while N > target_n and (4 * ng + 3 * np_ + 2 * n4 + 2 * n6 + nc - 4) > B.M and ng > 0 and pruned_count < max_orbits:
        r_t, J = eval_rJ(xg, yg, zg, vg, xa, zb, v12, t4, v4, t6, v6, vc)
        res_cur = float(torch.linalg.norm(r_t).item())
        col_norm = torch.clamp(torch.linalg.norm(J, dim=0), min=1e-12)
        Js = J / col_norm.unsqueeze(0)
        L = _td_cholesky_gram(Js)
        if L is None:
            break
        cols = 3 * ng + torch.arange(ng, dtype=torch.long, device=dev)
        E = Js[:, cols]
        sol = torch.cholesky_solve(E, L, upper=False)
        projs = (E * sol).sum(dim=0)
        null_fracs = torch.clamp(1.0 - projs, min=0.0)
        vg_t = _to_t(vg, dev)
        vg_scaled = torch.abs(vg_t) * col_norm[cols]
        costs = torch.where(null_fracs > 1e-8, vg_scaled / torch.sqrt(torch.clamp(null_fracs, min=1e-15)), torch.full_like(vg_scaled, 1e30))
        order = torch.argsort(costs).cpu().tolist()
        dof = (4 * ng + 3 * np_ + 2 * n4 + 2 * n6 + nc) - B.M
        max_b = min(batch_size, (dof - 1) // 4, (N - target_n + 23) // 24, ng - 1)
        if max_b < 1:
            break

        # Build trial candidate sets: batch sizes down to 1, plus top single orbits
        trials = []
        b = max_b
        while b >= 2:
            trials.append(order[:b])
            b = b // 2
        for idx in order[:12]:
            trials.append([idx])

        q_np = pack_np(xg, yg, zg, vg, xa, zb, v12, t4, v4, t6, v6, vc)
        accepted = False
        for idxs in trials:
            k_del = len(idxs)
            del_cols = torch.tensor([3 * ng + i for i in idxs], dtype=torch.long, device=dev)
            # Minimum scaled-norm step dq_s in ker(Js) such that dq_s[del_cols] = -v_s[del_cols]
            # Matrix M_sub = I - E_k^T (Js Js^T)^{-1} E_k
            Ek = Js[:, del_cols]
            Gk = torch.cholesky_solve(Ek, L, upper=False)
            P_null = torch.eye(k_del, dtype=torch.float64, device=dev) - Ek.T @ Gk
            rhs_k = -(vg_t[idxs] * col_norm[del_cols])
            try:
                coeff = torch.linalg.solve(P_null + 1e-12 * torch.eye(k_del, dtype=torch.float64, device=dev), rhs_k)
            except RuntimeError:
                continue
            dq_s = torch.zeros(J.shape[1], dtype=torch.float64, device=dev)
            dq_s[del_cols] = coeff
            dq_s = dq_s - Js.T @ (Gk @ coeff)
            dq_np = (dq_s / col_norm).cpu().numpy()
            if not np.all(np.isfinite(dq_np)):
                continue
            q_init = q_np + dq_np
            # Unpack and drop idxs
            keep = np.ones(ng, dtype=bool)
            keep[idxs] = False
            o = 0
            xg_n = np.clip(q_init[o:o + ng][keep], -max_coord, max_coord)
            o += ng
            yg_n = np.clip(q_init[o:o + ng][keep], -max_coord, max_coord)
            o += ng
            zg_n = np.clip(q_init[o:o + ng][keep], -max_coord, max_coord)
            o += ng
            vg_n = np.maximum(np.abs(q_init[o:o + ng][keep]), 1e-7)
            o += ng
            xa_n = np.clip(q_init[o:o + np_], -max_coord, max_coord)
            o += np_
            zb_n = np.clip(q_init[o:o + np_], -max_coord, max_coord)
            o += np_
            v12_n = np.maximum(np.abs(q_init[o:o + np_]), 1e-7)
            o += np_
            t4_n = np.clip(q_init[o:o + n4], -max_coord, max_coord)
            o += n4
            v4_n = np.maximum(np.abs(q_init[o:o + n4]), 1e-7)
            o += n4
            t6_n = np.clip(q_init[o:o + n6], -max_coord, max_coord)
            o += n6
            v6_n = np.maximum(np.abs(q_init[o:o + n6]), 1e-7)
            o += n6
            vc_n = max(abs(float(q_init[o])), 1e-7) if nc else 0.0

            _, res_try, it_try, xg2, yg2, zg2, wg2, xa2, zb2, w122, t42, w42, t62, w62, wc2 = solve_td_plain_gpu(
                B,
                xg_n, yg_n, zg_n, vg_n ** 2,
                xa_n, zb_n, v12_n ** 2,
                t4_n, v4_n ** 2,
                t6_n, v6_n ** 2,
                hc, vc_n ** 2,
                steps=50, win=20, lam0=1e-3, geo_tau=0.05, xmax=1.05,
            )
            nodes2, weights2 = expand_td(xg2, yg2, zg2, wg2, xa2, zb2, w122, t42, w42, t62, w62, hc, wc2)
            bd2 = float(1.0 - np.abs(nodes2).max())
            mw2 = float(weights2.min())
            if res_try < 1e-12 and mw2 > 0.0 and bd2 < 2e-4:
                res_p, _, xgp, ygp, zgp, wgp, xap, zbp, w12p, t4p, w4p, t6p, w6p, wcp = pull_td_nullspace_gpu(
                    B, xg2, yg2, zg2, wg2, xa2, zb2, w122, t42, w42, t62, w62, hc, wc2,
                    steps=15, target_bdist=3e-4,
                )
                nodes_p, weights_p = expand_td(xgp, ygp, zgp, wgp, xap, zbp, w12p, t4p, w4p, t6p, w6p, hc, wcp)
                bd_p = float(1.0 - np.abs(nodes_p).max())
                mw_p = float(weights_p.min())
                if res_p < 1e-12 and bd_p > bd2 and mw_p > 0.0:
                    xg2, yg2, zg2, wg2 = xgp, ygp, zgp, wgp
                    xa2, zb2, w122 = xap, zbp, w12p
                    t42, w42, t62, w62, wc2 = t4p, w4p, t6p, w6p, wcp
                    nodes2, weights2 = nodes_p, weights_p
                    bd2, mw2, res_try = bd_p, mw_p, res_p
            if res_try < 1e-12 and bd2 > 0.0 and mw2 > 0.0:
                xg, yg, zg, wg = xg2, yg2, zg2, wg2
                xa, zb, w12 = xa2, zb2, w122
                t4, w4, t6, w6, wc = t42, w42, t62, w62, wc2
                vg = np.sqrt(np.maximum(wg, 1e-16))
                v12 = np.sqrt(np.maximum(w12, 1e-16))
                v4 = np.sqrt(np.maximum(w4, 1e-16))
                v6 = np.sqrt(np.maximum(w6, 1e-16))
                vc = math.sqrt(max(wc, 1e-16)) if nc else 0.0
                ng = xg.size
                N = len(nodes2)
                pruned_count += k_del
                res_cur = res_try
                print(
                    f"  pruned -{k_del} (tot -{pruned_count}): N={N} (k24={ng} U={4*ng+3*np_+2*n4+2*n6+nc}/{B.M}) "
                    f"res={res_try:.2e} bdist={bd2:+.2e} min_w={mw2:.2e} it={it_try}",
                    flush=True,
                )
                accepted = True
                break
        if not accepted:
            break

    return (
        res_cur,
        xg, yg, zg, wg,
        xa, zb, w12,
        t4, w4,
        t6, w6,
        wc,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--in-rule", dest="in_rule", type=Path, required=True)
    ap.add_argument("--target-n", type=int, default=0, help="Stop pruning at this N (default: Z - 20)")
    ap.add_argument("--max-orbits", type=int, default=200)
    ap.add_argument("--max-coord", type=float, default=1.0 - 1e-6)
    ap.add_argument("--pull-steps", type=int, default=40)
    ap.add_argument("--target-bdist", type=float, default=2e-4)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=str, required=True)
    a = ap.parse_args()

    t0 = time.time()
    device = resolve_device(a.device)
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    B = CubeTdBasisGPU(a.degree, device)

    raw = unpack_rule(json.loads(a.in_rule.read_text(encoding="utf-8")))
    xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc = decompose_td_rule(
        raw["nodes"], raw["weights"]
    )
    U0 = 4 * xg.size + 3 * xa.size + 2 * t4.size + 2 * t6.size + int(hc)
    z_bound = math.ceil(math.comb(a.degree + 3, 3) / 4)
    target_n = a.target_n if a.target_n > 0 else (z_bound - 20)
    print(
        f"cube_td_prune_gpu deg={a.degree} M_Td={B.M} Z={z_bound} start_N={len(raw['weights'])} "
        f"(k24={xg.size} k12={xa.size} k4={t4.size} k6={t6.size} c={int(hc)} U={U0}/{B.M}) "
        f"target_N={target_n} device={dev_name}",
        flush=True,
    )

    res, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = prune_td_interior_gpu(
        B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
        target_n=target_n,
        max_coord=a.max_coord,
        max_orbits=a.max_orbits,
    )
    nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
    bdist = float(1.0 - np.abs(nodes).max())
    if res < 1e-11 and bdist < a.target_bdist and a.pull_steps > 0:
        res, _, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = pull_td_nullspace_gpu(
            B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
            steps=a.pull_steps, target_bdist=a.target_bdist,
        )
        nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
        bdist = float(1.0 - np.abs(nodes).max())
        if bdist <= 0.0:
            mv = pull_td_move_gpu(
                B, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc,
                margin=a.target_bdist,
            )
            if mv is not None:
                res, _, xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, wc = mv
                nodes, weights = expand_td(xg, yg, zg, wg, xa, zb, w12, t4, w4, t6, w6, hc, wc)
                bdist = float(1.0 - np.abs(nodes).max())

    min_w = float(weights.min())
    dt = time.time() - t0
    print(
        f"DONE deg={a.degree} N={len(nodes)} (Z={z_bound}) res={res:.2e} "
        f"bdist={bdist:+.2e} min_w={min_w:.2e} ({dt:.1f}s)",
        flush=True,
    )
    if res >= 1e-12 or bdist <= 0.0 or min_w <= 0.0:
        print("failed to produce valid PI rule", flush=True)
        return 1

    out_path = Path(a.out.replace("{N}", str(len(nodes))))
    in_rel = os.path.relpath(a.in_rule, ROOT_DIR) if a.in_rule.is_absolute() else str(a.in_rule)
    cmd = "python code_gpu/cube_td_prune_gpu.py " + shlex.join([
        "--degree", str(a.degree),
        "--in-rule", in_rel,
        "--target-n", str(target_n),
        "--max-orbits", str(a.max_orbits),
        "--pull-steps", str(a.pull_steps),
        "--target-bdist", f"{a.target_bdist:.17g}",
        "--out", str(out_path),
    ])
    rule = {
        "id": f"CA-C3-{a.degree:02d}-{len(nodes)}-PI-MPC",
        "family": "minimal_pointcount_for_degree_n_PI",
        "domain": "cube",
        "dimension": 3,
        "degree": a.degree,
        "points": len(nodes),
        "quality": "PI",
        "symmetry": "demi",
        "origin": "found",
        "method": (
            f"Td-orbit pruning along ker(J) on GPU FP64 at degree {a.degree} starting from "
            f"{raw.get('id', a.in_rule.name)} ({len(raw['weights'])} -> {len(nodes)} nodes)"
        ),
        "author": "Antigravity (AI-assisted)",
        "reproduce": {
            "script": "code_gpu/cube_td_prune_gpu.py",
            "seed": 0,
            "command": cmd,
        },
        "status": "numerical",
        "residual_reported": float(res),
        "nodes": nodes.tolist(),
        "weights": weights.tolist(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps_rule(rule).rstrip("\n") + "\n", encoding="utf-8")
    print(f"WROTE {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
