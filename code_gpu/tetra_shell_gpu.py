#!/usr/bin/env python3
"""GPU FP64 tetrahedron shell-start solver for A4 (chiral) and S4 (full) rules.

Builds the nested tetrahedral shell start of code/tetra_shell_start.py in
square-root barycentric angle space, initializes orbit weights with regularized
variable projection on GPU, and solves the invariant moment system in Duffy
coordinates with column-scaled projected Levenberg-Marquardt on CUDA (PyTorch FP64).

Example:
    python code_gpu/tetra_shell_gpu.py --degree 65 --extra 700 --out /tmp/tetra65.json
"""

import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
CODE_DIR = os.path.join(ROOT_DIR, "code")
for _p in (SCRIPT_DIR, CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sym_elim as se  # noqa: E402
import tetra_shell_start as tss  # noqa: E402
from rule_io import dumps_rule  # noqa: E402
from tetra_orbit_chain_gpu import (  # noqa: E402
    GPUTetraBasis,
    GPUOrbitProblem,
    build_invariant_blocks_gpu,
    extract_orbits,
    monomial_error_tetra_gpu,
    orbit_l2_minimize_gpu,
    resolve_device,
    solve_lm_scaled_gpu,
    validate_and_expand_gpu,
)


@torch.no_grad()
def varpro_init_weights_gpu(prob, x, reg=1e-4):
    """Regularized least-squares initialization of orbit weights on GPU."""
    nq = int(prob.off[-1])
    w0 = x[nq:].copy()
    r_t = prob.res_t(x)
    j_t = prob.jac_t(x)
    a_t = j_t[:, nq:]
    w0_t = torch.tensor(w0, dtype=torch.float64, device=prob.device)
    target_t = a_t @ w0_t - r_t
    ata = a_t.T @ a_t
    ata.diagonal().add_(reg)
    rhs = a_t.T @ target_t + reg * w0_t
    L, info = torch.linalg.cholesky_ex(ata, upper=False)
    if int(info.item()) != 0:
        return x
    w_vp = torch.cholesky_solve(rhs.unsqueeze(1), L, upper=False).squeeze(1).cpu().numpy()
    w_vp = np.maximum(w_vp, 0.1 * w0)
    x_out = x.copy()
    x_out[nq:] = w_vp
    return x_out


@torch.no_grad()
def relax_seeds_gpu(seeds, perms, steps, spacing, device, power=4.0):
    """GPU-accelerated tangential Riesz relaxation of shell representatives."""
    reps = []
    seen = set()
    perm_idx = [list(p) for p in perms]
    for u in seeds:
        u_arr = np.asarray(u, dtype=np.float64)
        canon = max(tuple(np.round(u_arr[p], 8)) for p in perm_idx)
        if canon not in seen:
            seen.add(canon)
            reps.append(u_arr)
    reps_np = np.array(reps, dtype=np.float64)
    free = []
    active = []
    for r in reps_np:
        imgs = np.array([r[p] for p in perm_idx])
        stab = int(np.sum(np.linalg.norm(imgs - r[None, :], axis=1) < 1e-9))
        m = r.min()
        act = np.abs(r - m) < 1e-9
        free.append(stab == 1)
        active.append(act)
    free_np = np.array(free, dtype=bool)
    active_np = np.array(active, dtype=bool)
    if not np.any(free_np) or steps <= 0:
        return list(reps_np)

    cutoff = 2.5 * spacing
    cutoff2 = cutoff * cutoff
    reps_t = torch.tensor(reps_np, dtype=torch.float64, device=device)
    perm_t = torch.tensor(perm_idx, dtype=torch.long, device=device)
    free_idx = torch.tensor(np.nonzero(free_np)[0], dtype=torch.long, device=device)
    act_t = torch.tensor(active_np[free_np], dtype=torch.bool, device=device)
    not_act_t = ~act_t
    n_free = free_idx.numel()
    exp_pow = -0.5 * (power + 2.0)

    for _ in range(steps):
        allpts = reps_t[:, perm_t].reshape(-1, 4)
        rf = reps_t[free_idx]
        diff = rf.unsqueeze(1) - allpts.unsqueeze(0)
        dist2 = (diff * diff).sum(dim=-1)
        mask = (dist2 > 1e-24) & (dist2 < cutoff2)
        w = torch.where(mask, torch.clamp(dist2, min=1e-24).pow(exp_pow), torch.zeros_like(dist2))
        forces = torch.einsum("ij,ijk->ik", w, diff)
        forces = torch.where(act_t, torch.zeros_like(forces), forces)
        x = torch.where(act_t, torch.zeros_like(rf), rf)
        nx2 = (x * x).sum(dim=-1, keepdim=True)
        proj = torch.where(nx2 > 0.0, (forces * x).sum(dim=-1, keepdim=True) / torch.clamp(nx2, min=1e-300), torch.zeros_like(nx2))
        forces = forces - proj * x
        flens = torch.linalg.norm(forces, dim=-1)
        med = float(torch.median(flens).item())
        if med <= 0.0:
            break
        scale = 0.05 * spacing / max(med, 1e-300)
        move = forces * scale
        mlen = torch.linalg.norm(move, dim=-1, keepdim=True)
        cap = 0.2 * spacing
        move = torch.where(mlen > cap, move * (cap / torch.clamp(mlen, min=1e-300)), move)

        m_val = torch.where(act_t, rf, torch.full_like(rf, 1e9)).min(dim=-1, keepdim=True).values
        act_cnt = act_t.to(torch.float64).sum(dim=-1, keepdim=True)
        norm_rest = torch.sqrt(torch.clamp(1.0 - act_cnt * m_val * m_val, min=0.0))
        rest = torch.where(act_t, torch.zeros_like(rf), torch.clamp(rf + move, min=0.0))
        rn = torch.clamp(torch.linalg.norm(rest, dim=-1, keepdim=True), min=1e-300)
        rest = rest / rn * norm_rest

        low = not_act_t & (rest < m_val + 1e-6)
        has_low = low.any(dim=-1)
        if bool(has_low.any().item()):
            rest_np = rest.cpu().numpy()
            act_f_np = active_np[free_np]
            low_np = low.cpu().numpy()
            m_np = m_val.squeeze(-1).cpu().numpy()
            nr_np = norm_rest.squeeze(-1).cpu().numpy()
            for ii in np.nonzero(has_low.cpu().numpy())[0]:
                li = low_np[ii]
                ai = act_f_np[ii]
                rest_np[ii, li] = m_np[ii] + 1e-6
                other = (~li) & (~ai)
                if np.any(other):
                    rem = math.sqrt(max(0.0, nr_np[ii] ** 2 - float(np.sum(rest_np[ii, li] ** 2))))
                    rest_np[ii, other] *= rem / max(float(np.linalg.norm(rest_np[ii, other])), 1e-300)
            rest = torch.tensor(rest_np, dtype=torch.float64, device=device)

        rf_new = torch.where(act_t, m_val.expand_as(rf), rest)
        reps_t[free_idx] = rf_new

    return list(reps_t.cpu().numpy())


def build_shell_orbits(group, group_name, degree, extra, first, spacing, ring_spacing,
                       twist, edge_twist, relax, min_unk, device):
    """Construct deterministic shell start and decompose into symmetry orbits."""
    chiral = (group_name == "a4")
    tw = twist if chiral else 0.0
    etw = edge_twist if chiral else 0.0
    axis = 0
    while True:
        bary, info = tss.build_start(
            degree,
            extra=extra,
            a=first,
            c=spacing,
            twist=tw,
            edge_twist=etw,
            chiral=chiral,
            axis=axis,
            ring_c=ring_spacing,
            relax=0,
        )
        nodes = bary[:, 1:]
        weights = np.full(len(nodes), (1.0 / 6.0) / len(nodes), dtype=float)
        orbits = se.decompose(group, nodes, weights)
        unk = sum(len(orb[1]) + 1 for orb in orbits)
        if unk >= min_unk or axis >= 200:
            info["axis_added"] = axis
            break
        axis += 1

    if relax > 0:
        orig_relax = tss.relax_seeds
        tss.relax_seeds = lambda seeds, perms, steps, sp, power=4.0: relax_seeds_gpu(
            seeds, perms, steps, sp, device, power=power
        )
        try:
            bary, info = tss.build_start(
                degree,
                extra=extra,
                a=first,
                c=spacing,
                twist=tw,
                edge_twist=etw,
                chiral=chiral,
                axis=axis,
                ring_c=ring_spacing,
                relax=relax,
            )
        finally:
            tss.relax_seeds = orig_relax
        info["axis_added"] = axis
        nodes = bary[:, 1:]
        weights = np.full(len(nodes), (1.0 / 6.0) / len(nodes), dtype=float)
        orbits = se.decompose(group, nodes, weights)

    return orbits, info


def save_rule_json(path, degree, pts, wts, err, group_name, seed, cmd, info):
    """Write a numerical atlas JSON rule file."""
    npts = len(wts)
    sym_label = {"a4": "chiral", "s4": "full"}[group_name]
    rule = {
        "id": f"CA-T3-{degree:02d}-{npts}-PI-MPC",
        "family": "minimal_pointcount_for_degree_n_PI",
        "domain": "simplex",
        "dimension": 3,
        "degree": degree,
        "points": npts,
        "quality": "PI",
        "symmetry": sym_label,
        "origin": "found",
        "method": (
            f"Nested tetrahedral shells start in square-root barycentric angle space "
            f"(group={group_name}, Z={info['Z']}, axis+={info['axis_added']}, shells={len(info['shells'])}) "
            f"solved on GPU FP64 with varpro weight init and column-scaled projected LM in Duffy coordinates"
        ),
        "author": "Antigravity (AI-assisted)",
        "reproduce": {
            "script": "code_gpu/tetra_shell_gpu.py",
            "seed": seed,
            "command": cmd,
        },
        "status": "numerical",
        "residual_reported": float(err),
        "nodes": np.asarray(pts, dtype=float).tolist(),
        "weights": np.asarray(wts, dtype=float).tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_rule(rule).rstrip("\n") + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--extra", type=int, default=0, help="Target N = Z + extra")
    parser.add_argument("--extra-list", type=str, default="", help="Comma-separated list of extra counts to try")
    parser.add_argument("--group", choices=("a4", "s4"), default="a4")
    parser.add_argument("--first", type=float, default=None)
    parser.add_argument("--spacing", type=float, default=None)
    parser.add_argument("--ring-spacing", type=float, default=None)
    parser.add_argument("--relax", type=int, default=60)
    parser.add_argument("--twist", type=float, default=0.25)
    parser.add_argument("--edge-twist", type=float, default=0.25)
    parser.add_argument("--extra-unknowns", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=250)
    parser.add_argument("--stag-win", type=int, default=30)
    parser.add_argument("--margin", type=float, default=1e-5, help="Initial Duffy box margin during LM")
    parser.add_argument("--no-varpro", action="store_true")
    parser.add_argument("--l2", action="store_true")
    parser.add_argument("--l2-iter", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = resolve_device(args.device)
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    t0 = perf_counter()

    group = se.make_group(se.GENS[args.group])
    basis = GPUTetraBasis(args.degree, device)
    blocks, inv_dim = build_invariant_blocks_gpu(group, basis, args.seed)
    prob = GPUOrbitProblem(basis, blocks, inv_dim)
    print(
        f"tetra_shell_gpu deg={args.degree} group={args.group} M_G={prob.M} "
        f"device={dev_name} setup={perf_counter() - t0:.2f}s",
        flush=True,
    )

    extras = [int(v.strip()) for v in args.extra_list.split(",") if v.strip()] if args.extra_list else [args.extra]
    for extra in extras:
        ts = perf_counter()
        orbits, info = build_shell_orbits(
            group, args.group, args.degree, extra,
            args.first, args.spacing, args.ring_spacing,
            args.twist, args.edge_twist, args.relax,
            prob.M + args.extra_unknowns,
            device,
        )
        x = prob.setup(orbits)
        npts = sum(orb[0].size for orb in orbits)
        r0 = float(torch.linalg.norm(prob.res_t(x)).item())
        if not args.no_varpro:
            x = varpro_init_weights_gpu(prob, x)
        rvp = float(torch.linalg.norm(prob.res_t(x)).item())
        print(
            f"start deg={args.degree} extra={extra} N={npts} (Z={info['Z']}) "
            f"orbits={len(orbits)} unk={len(x)}/{prob.M} axis+={info['axis_added']} "
            f"res0={r0:.2e} vp={rvp:.2e}",
            flush=True,
        )
        x, c = solve_lm_scaled_gpu(
            prob,
            x,
            max_iter=args.iterations,
            tol=1e-28,
            scaled=True,
            stag_win=args.stag_win,
            stag_gain=0.01,
            margin=args.margin,
        )
        if c > 1e-26 and args.margin > 0.0:
            x, c = solve_lm_scaled_gpu(
                prob,
                x,
                max_iter=60,
                tol=1e-29,
                scaled=True,
                stag_win=0,
                margin=0.0,
            )
        rn = math.sqrt(2.0 * c)
        pts, _ = prob.points(x)
        min_b = float(se.bary(pts).min())
        w_vec = x[int(prob.off[-1]):]
        min_w = float(w_vec.min())
        if rn < 1e-12 and min_w <= 1e-14:
            orbits_cur = extract_orbits(prob, x)
            orbits_nz = [orb for orb in orbits_cur if orb[2] > 1e-14]
            if 0 < len(orbits_nz) < len(orbits_cur):
                x_nz = prob.setup(orbits_nz)
                x_nz, c_nz = solve_lm_scaled_gpu(
                    prob, x_nz, max_iter=60, tol=1e-29, scaled=True, stag_win=0, margin=args.margin,
                )
                if c_nz > 1e-26 and args.margin > 0.0:
                    x_nz, c_nz = solve_lm_scaled_gpu(
                        prob, x_nz, max_iter=60, tol=1e-29, scaled=True, stag_win=0, margin=0.0,
                    )
                rn_nz = math.sqrt(2.0 * c_nz)
                pts_nz, _ = prob.points(x_nz)
                min_b_nz = float(se.bary(pts_nz).min())
                min_w_nz = float(x_nz[int(prob.off[-1]):].min())
                if rn_nz < 1e-12 and min_b_nz > 0.0 and min_w_nz > 0.0:
                    orbits = orbits_nz
                    x, c, rn, min_b, min_w = x_nz, c_nz, rn_nz, min_b_nz, min_w_nz
                    npts = sum(orb[0].size for orb in orbits)
                    print(
                        f"  dropped zero-weight orbits -> N={npts} res={rn:.2e} "
                        f"min_bary={min_b:.2e} min_w={min_w:.2e}",
                        flush=True,
                    )
        print(
            f"  LM done deg={args.degree} N={npts} res={rn:.2e} min_bary={min_b:.2e} "
            f"min_w={min_w:.2e} ({perf_counter() - ts:.1f}s)",
            flush=True,
        )
        if rn > 1e-12 or min_b <= 0.0 or min_w <= 0.0:
            continue
        if args.l2:
            orbits_sol = extract_orbits(prob, x)
            orbits_sol = orbit_l2_minimize_gpu(prob, orbits_sol, max_iter=args.l2_iter)
            x = prob.setup(orbits_sol)
        res = validate_and_expand_gpu(group, prob, x, args.degree)
        if res is None:
            print("  validation failed (boundary/weight/monomial)", flush=True)
            continue
        pts, wts, err, min_b, min_w = res
        out_path = Path(str(args.out).replace("{N}", str(len(wts))))
        cmd_args = [
            "--degree", str(args.degree),
            "--extra", str(extra),
            "--group", args.group,
            "--relax", str(args.relax),
            "--iterations", str(args.iterations),
            "--margin", f"{args.margin:.17g}",
            "--seed", str(args.seed),
            "--out", str(out_path),
        ]
        if args.first is not None:
            cmd_args.extend(["--first", f"{args.first:.17g}"])
        if args.spacing is not None:
            cmd_args.extend(["--spacing", f"{args.spacing:.17g}"])
        if args.ring_spacing is not None:
            cmd_args.extend(["--ring-spacing", f"{args.ring_spacing:.17g}"])
        if args.group == "a4":
            cmd_args.extend(["--twist", f"{args.twist:.17g}", "--edge-twist", f"{args.edge_twist:.17g}"])
        if args.extra_unknowns:
            cmd_args.extend(["--extra-unknowns", str(args.extra_unknowns)])
        if args.no_varpro:
            cmd_args.append("--no-varpro")
        if args.l2:
            cmd_args.extend(["--l2", "--l2-iter", str(args.l2_iter)])
        cmd = "python code_gpu/tetra_shell_gpu.py " + shlex.join(cmd_args)
        save_rule_json(out_path, args.degree, pts, wts, err, args.group, args.seed, cmd, info)
        print(
            f"SOLUTION deg={args.degree} N={len(wts)} monomial_err={err:.2e} "
            f"min_bary={min_b:.2e} min_w={min_w:.2e} -> {out_path}",
            flush=True,
        )
        return 0

    print("no solution found", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
