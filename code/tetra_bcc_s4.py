#!/usr/bin/env python3
"""Deterministic S4 (full tetrahedral symmetry) PI solver from an unrotated BCC lattice.

Starting geometry (zero randomness, zero annealing):
1. Generate the unrotated BCC lattice (2Z)^3 U (2Z + 1)^3 inside the regular
   tetrahedron of integer half-width L, where barycentric coordinates are
   u = (L + x + y + z, L + x - y - z, L - x + y - z, L - x - y + z) / (4 L).
   The 6 mirror planes of Td (x = +/-y, y = +/-z, z = +/-x) naturally carry
   high mirror-plane (o12m) and axis (o4, o6) saturation.
2. Apply an S4-equivariant wall offset u_e = (u + a_wall) / (1 + 4 a_wall) and
   equilibrium power warp lambda_i = u_{e,i}^p / sum_j u_{e,j}^p (default p = 1.9)
   with exact Jacobian weights w_i proportional to prod(u_{e,i}^{p-1}) / (sum u_e^p)^4.
3. Solve the S4-invariant Dubiner moment equations via code/tetra_orbit_chain.py,
   prune zero-weight orbits, and optionally polish strictly inside.
"""
import argparse
import json
from rule_io import dumps_rule
import math
from pathlib import Path
import shlex
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import po_elim
import sym_elim as se
import tetra_orbit_chain as toc

S4_GROUP = se.make_group(se.GENS["s4"])
ORBIT_CACHE = {}


def make_s4_orbit(bary):
    """Return the S4 Orbit object and Duffy coordinates for a barycentric representative."""
    x = bary[1:]
    stab = se.stabilizer(S4_GROUP, x, 1e-6)
    ob = ORBIT_CACHE.get(stab)
    if ob is None:
        ob = se.Orbit(S4_GROUP, stab)
        ORBIT_CACHE[stab] = ob
    if ob.e > 0:
        y = np.linalg.lstsq(ob.E, x - ob.F[0], rcond=None)[0]
    else:
        y = np.zeros(0)
    return ob, se.duffy_inv(y)


def build_bcc_orbits(half_width, a_wall=0.015, power=1.9, u_max=1.0):
    """Construct S4 orbits of the unrotated BCC lattice of integer half-width L."""
    L = int(half_width)
    orbits_u = {}
    for parity in (0, 1):
        for x in range(-L, L + 1):
            if (x & 1) != parity:
                continue
            for y in range(-L, L + 1):
                if (y & 1) != parity or y > x:
                    continue
                for z in range(-L, L + 1):
                    if (z & 1) != parity or abs(z) > y:
                        continue
                    l0 = L + x + y + z
                    l1 = L + x - y - z
                    l2 = L - x + y - z
                    l3 = L - x - y + z
                    if min(l0, l1, l2, l3) <= 0:
                        continue
                    s = tuple(sorted([l0, l1, l2, l3], reverse=True))
                    if s in orbits_u:
                        continue
                    u = np.array(s, dtype=float) / (4.0 * L)
                    if u[0] > u_max:
                        continue
                    orbits_u[s] = u

    items = []
    tot_mass = 0.0
    for u in orbits_u.values():
        ue = (u + a_wall) / (1.0 + 4.0 * a_wall)
        bary = ue ** power
        ns = float(np.sum(bary))
        bary = bary / ns
        ob, q = make_s4_orbit(bary)
        wr = float(np.prod(ue ** (power - 1.0)) / (ns ** 4))
        items.append((ob, q, wr))
        tot_mass += ob.size * wr
    w_scale = (1.0 / 6.0) / tot_mass
    orbs = [(ob, q, wr * w_scale) for ob, q, wr in items]
    n_pts = sum(ob.size for ob, _, _ in orbs)
    n_unk = sum(ob.e + 1 for ob, _, _ in orbs)
    return orbs, n_pts, n_unk


def choose_half_width(inv_dim, min_extra_unk, a_wall=0.015, power=1.9, u_max=1.0):
    """Pick the smallest integer half-width L with unknowns >= inv_dim + min_extra_unk."""
    L = 3
    while True:
        orbs, n_pts, n_unk = build_bcc_orbits(L, a_wall=a_wall, power=power, u_max=u_max)
        if n_unk >= inv_dim + min_extra_unk:
            return L, orbs, n_pts, n_unk
        L += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int, help="Exactness degree on the tetrahedron")
    parser.add_argument("--L", type=int, default=0, help="Integer BCC half-width (0 = automatic)")
    parser.add_argument("--extra-unk", type=int, default=-1, help="Minimum excess S4 unknowns (-1 = 0.16 * M_S4)")
    parser.add_argument("--a-wall", type=float, default=0.015, help="Wall offset before power warp")
    parser.add_argument("--power", type=float, default=1.9, help="Equilibrium power warp exponent")
    parser.add_argument("--shell-weights", action="store_true",
                        help="Blend BCC weights toward sqrt(product of barycentric coordinates)")
    parser.add_argument("--u-max", type=float, default=1.0, help="Optional vertex-tip cutoff in u-space")
    parser.add_argument("--iterations", type=int, default=250, help="Maximum LM iterations")
    parser.add_argument("--stag-win", type=int, default=35, help="Stagnation window in LM")
    parser.add_argument("--stag-gain", type=float, default=0.01, help="Minimum relative cost drop over stag-win")
    parser.add_argument("--pull-inside", type=float, default=0.0, help="Duffy interior margin for polish")
    parser.add_argument("--pull-iter", type=int, default=50, help="Maximum LM iterations for pull-inside polish")
    parser.add_argument("--l2", action="store_true", help="Run orbit-space L2 weight minimisation after solve")
    parser.add_argument("--l2-iter", type=int, default=40, help="Maximum orbit-space L2 iterations")
    parser.add_argument("--seed", type=int, default=42, help="Seed for invariant Dubiner subspace QR sampling")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for solution and sidecar")
    parser.add_argument("--rule-json", type=Path, default=None, help="Optional path to write an atlas rule JSON")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    basis = toc.AnalyticTetraBasis(args.degree)
    blocks, inv_dim = toc.build_invariant_blocks(S4_GROUP, basis, seed=args.seed)
    prob = toc.FastOrbitProblem(basis, blocks, inv_dim)
    if args.L > 0:
        L = args.L
        orbs, n_pts, n_unk = build_bcc_orbits(L, a_wall=args.a_wall, power=args.power, u_max=args.u_max)
    else:
        eu = max(20, int(round(0.16 * inv_dim))) if args.extra_unk < 0 else args.extra_unk
        L, orbs, n_pts, n_unk = choose_half_width(
            inv_dim,
            eu,
            a_wall=args.a_wall,
            power=args.power,
            u_max=args.u_max,
        )
    x0 = prob.setup(orbs)
    if args.shell_weights:
        x0 = toc.shell_weight_start(prob, x0)
    r_init = float(np.linalg.norm(prob.res(x0)))
    print(
        f"start: degree={args.degree} L={L} N={n_pts} unk={n_unk}/{inv_dim} "
        f"r_init={r_init:.4f} setup={perf_counter() - t0:.2f}s",
        flush=True,
    )

    x, cost = toc.solve_lm_scaled(
        prob,
        x0,
        max_iter=args.iterations,
        tol=1e-26,
        scaled=True,
        stag_win=args.stag_win,
        stag_gain=args.stag_gain,
    )
    res_norm = math.sqrt(max(0.0, 2.0 * cost))
    print(f"solve: res={res_norm:.3e} elapsed={perf_counter() - t0:.2f}s", flush=True)
    if res_norm >= 1e-12:
        print("did not converge to tolerance 1e-12", flush=True)
        sys.exit(1)

    pts, wts = se.expand(S4_GROUP, prob, x)
    keep = wts > 1e-12
    pts = pts[keep]
    wts = wts[keep]

    if args.pull_inside > 0.0:
        orbs_k = se.decompose(S4_GROUP, pts, wts)
        x_k = prob.setup(orbs_k)
        nq = prob.off[-1]
        lo_orig, hi_orig = prob.bounds()
        lo_in = lo_orig.copy()
        hi_in = hi_orig.copy()
        lo_in[:nq] = args.pull_inside
        hi_in[:nq] = 1.0 - args.pull_inside
        orig_bounds = prob.bounds
        prob.bounds = lambda: (lo_in, hi_in)
        x_try, c_try = toc.solve_lm_scaled(
            prob,
            np.clip(x_k, lo_in, hi_in),
            max_iter=args.pull_iter,
            tol=1e-28,
            scaled=True,
            stag_win=15,
            stag_gain=0.01,
        )
        prob.bounds = orig_bounds
        res_try = math.sqrt(max(0.0, 2.0 * c_try))
        print(f"pull-inside({args.pull_inside}): res={res_try:.3e} elapsed={perf_counter() - t0:.2f}s", flush=True)
        if res_try < 1e-12 and float(x_try[nq:].min()) > 0.0:
            pts, wts = se.expand(S4_GROUP, prob, x_try)
            keep = wts > 1e-12
            pts = pts[keep]
            wts = wts[keep]
            res_norm = res_try

    if args.l2:
        orbs_k = se.decompose(S4_GROUP, pts, wts)
        l2_orbs = toc.orbit_l2_minimize(prob, orbs_k, max_iter=args.l2_iter)
        x_l2 = prob.setup(l2_orbs)
        res_norm = float(np.linalg.norm(prob.res(x_l2)))
        pts, wts = se.expand(S4_GROUP, prob, x_l2)

    bary = np.column_stack([1.0 - pts.sum(axis=1), pts])
    min_w = float(np.min(wts))
    min_b = float(np.min(bary))
    monom_err = float(po_elim.monomial_error("tetra", args.degree, pts, wts))
    print(
        f"verified numerically: N={len(pts)} res={res_norm:.3e} monom={monom_err:.3e} "
        f"min_w={min_w:.3e} min_bary={min_b:.3e} total={perf_counter() - t0:.2f}s",
        flush=True,
    )

    arr = np.column_stack([pts, wts])
    npy_path = args.out / f"tetra-d{args.degree}-n{len(pts)}-s{args.seed}.npy"
    np.save(npy_path, arr)
    cmd_str = "python " + " ".join(shlex.quote(a) for a in sys.argv)
    meta = {
        "degree": args.degree,
        "L": L,
        "points": int(len(pts)),
        "seed": args.seed,
        "command": cmd_str,
        "res_norm": res_norm,
        "monom_err": monom_err,
        "min_w": min_w,
        "min_bary": min_b,
    }
    meta_path = args.out / f"tetra-d{args.degree}-n{len(pts)}-s{args.seed}.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    if args.rule_json is not None:
        rule = {
            "id": f"CA-T3-{args.degree:02d}-{len(pts)}-PI-MPC",
            "family": "minimal_pointcount_for_degree_n_PI",
            "domain": "tetra",
            "dimension": 3,
            "degree": args.degree,
            "points": int(len(pts)),
            "quality": "PI",
            "symmetry": "full",
            "origin": "found",
            "method": (
                f"Deterministic S4 unrotated BCC lattice in regular tetrahedron (L={L}, "
                f"a_wall={args.a_wall}, power={args.power}) solved directly in the S4-invariant "
                f"Dubiner basis (code/tetra_bcc_s4.py)."
            ),
            "author": "Antigravity (AI-assisted)",
            "reproduce": {
                "script": "code/tetra_bcc_s4.py",
                "seed": args.seed,
                "command": cmd_str,
            },
            "status": "numerical",
            "residual_reported": monom_err,
            "nodes": pts.tolist(),
            "weights": wts.tolist(),
        }
        args.rule_json.parent.mkdir(parents=True, exist_ok=True)
        args.rule_json.write_text(dumps_rule(rule).rstrip("\n") + "\n")
        print(f"wrote rule JSON: {args.rule_json}", flush=True)


if __name__ == "__main__":
    main()
