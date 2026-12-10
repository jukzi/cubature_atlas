#!/usr/bin/env python3
"""Deterministic S4 (full tetrahedral symmetry) PI search from staggered recursive simplicial shells on S^3_+.

Starting geometry (zero randomness, zero annealing):
1. Map barycentric coordinates lambda in Delta_3 to the positive octant of S^3_+ via
   u_i = sqrt(lambda_i).
2. Place concentric closed tetrahedral shells at equidistant geodesic depths
   delta_s = (r0 + s * dr) * pi / degree.
3. Populate each shell with exact S4 symmetry:
   - 4 shell vertices (o4),
   - 6 edges subdivided into m_s segments (edge midpoint o6, interior edge points o12m
     on mirror planes),
   - 4 triangular faces filled by nested 2D geodesic triangle rings on S^2_+ with
     S4-equivariant alternating half-step stagger: even rings use tf = j / m_ring
     (vertices and even midpoints on mirror planes o12m), odd rings use
     tf = (j + 0.5) / m_ring (odd midpoints on mirror planes o12m),
   - face centers (o4) and optional centroid (o1).
4. Assign equilibrium Jacobian weights w_i proportional to u_0 * u_1 * u_2 * u_3 and
   solve the S4-invariant Dubiner moment equations via code/tetra_orbit_chain.py.
   Because M_S4(d) is roughly half of M_A4(d), the linear algebra is ~8x faster than A4
   at high degrees, and subsequent S4 demotion (24 -> 12m -> 4/6) saturates the mirror
   planes and 1D axes.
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
DMAX_3D = math.asin(0.5)
DMAX_2D = math.asin(1.0 / math.sqrt(3.0))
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


def build_staggered_s4_shells(degree, inv_dim, r0_fac=0.78, dr_fac=0.86, extra_unk=24):
    """Construct staggered closed recursive S4 simplicial shells on S^3_+."""
    scale = math.pi / degree
    deltas = []
    s_idx = 0
    while True:
        d = (r0_fac + s_idx * dr_fac) * scale
        if d >= DMAX_3D - 0.18 * scale:
            break
        deltas.append(d)
        s_idx += 1

    shell_geom = []
    for d in deltas:
        sd = math.sin(d)
        cd = math.cos(d)
        u_hi = math.sqrt(max(1e-12, 1.0 - 3.0 * sd * sd))
        dot = 2.0 * u_hi * sd + 2.0 * sd * sd
        edge_len = math.acos(max(-1.0, min(1.0, dot)))
        r_edge = math.sqrt(max(1e-12, 1.0 - 2.0 * sd * sd))
        phi_min = math.asin(min(0.999999, sd / r_edge))
        phi_max = 0.5 * math.pi - phi_min
        psi0 = math.asin(min(0.999999, sd / cd))
        shell_geom.append((d, sd, cd, u_hi, edge_len, r_edge, phi_min, phi_max, psi0))

    has_cent = len(deltas) == 0 or (DMAX_3D - deltas[-1]) > 0.45 * scale

    def generate_points(h_fac):
        h = h_fac * scale
        pts = []
        sdesc = []
        for si, (_, sd, cd, u_hi, edge_len, r_edge, phi_min, phi_max, psi0) in enumerate(shell_geom):
            m = max(1, int(round(edge_len / h)))
            n_sh = 4
            pts.append((4, 2, [u_hi, sd, sd, sd]))
            if m >= 2:
                for j in range(1, m // 2 + 1):
                    phi = phi_min + (j / m) * (phi_max - phi_min)
                    if 2 * j == m:
                        sz = 6
                        uk = 2
                    else:
                        sz = 12
                        uk = 3
                    n_sh += sz
                    pts.append((sz, uk, [r_edge * math.cos(phi), r_edge * math.sin(phi), sd, sd]))
            if m >= 3:
                dr_2d = (math.sqrt(3.0) / 2.0) * h / cd
                r_idx = 1
                while True:
                    psi = psi0 + r_idx * dr_2d
                    if psi >= DMAX_2D - 0.35 * dr_2d:
                        if DMAX_2D - (psi0 + (r_idx - 1) * dr_2d) > 0.65 * dr_2d:
                            c_val = cd / math.sqrt(3.0)
                            n_sh += 4
                            pts.append((4, 2, [c_val, c_val, c_val, sd]))
                        break
                    t_psi = math.tan(psi)
                    if t_psi >= 1.0 / math.sqrt(2.0):
                        break
                    ring_len = cd * math.cos(psi) * (0.5 * math.pi - 2.0 * math.asin(t_psi))
                    m_ring = max(1, int(round(ring_len / h)))
                    phi_lo = math.asin(t_psi)
                    dphi = 0.5 * math.pi - 2.0 * phi_lo
                    stagger = (si + r_idx) % 2
                    if stagger == 0:
                        u_rv = math.sqrt(max(1e-12, cd * cd - 2.0 * (cd * math.sin(psi)) ** 2))
                        n_sh += 12
                        pts.append((12, 3, [u_rv, cd * math.sin(psi), cd * math.sin(psi), sd]))
                        for j in range(1, m_ring // 2 + 1):
                            phi = phi_lo + (j / m_ring) * dphi
                            u0 = cd * math.cos(psi) * math.cos(phi)
                            u1 = cd * math.cos(psi) * math.sin(phi)
                            u2 = cd * math.sin(psi)
                            if 2 * j == m_ring:
                                sz = 12
                                uk = 3
                            else:
                                sz = 24
                                uk = 4
                            n_sh += sz
                            pts.append((sz, uk, [u0, u1, u2, sd]))
                    else:
                        for j in range((m_ring + 1) // 2):
                            tf = (j + 0.5) / m_ring
                            phi = phi_lo + tf * dphi
                            u0 = cd * math.cos(psi) * math.cos(phi)
                            u1 = cd * math.cos(psi) * math.sin(phi)
                            u2 = cd * math.sin(psi)
                            if 2 * j + 1 == m_ring:
                                sz = 12
                                uk = 3
                            else:
                                sz = 24
                                uk = 4
                            n_sh += sz
                            pts.append((sz, uk, [u0, u1, u2, sd]))
                    r_idx += 1
            sdesc.append((m, n_sh))
        if has_cent:
            pts.append((1, 1, [0.5, 0.5, 0.5, 0.5]))
            sdesc.append((0, 1))
        return pts, sdesc

    best = None
    for h_fac in np.linspace(1.45, 0.60, 171):
        pts, sdesc = generate_points(float(h_fac))
        tot_n = sum(p[0] for p in pts)
        tot_u = sum(p[1] for p in pts)
        if tot_u >= inv_dim + extra_unk:
            if best is None or tot_n < best[0] or (tot_n == best[0] and tot_u < best[1]):
                best = (tot_n, tot_u, float(h_fac), pts, sdesc)
    if best is None:
        raise RuntimeError("No shell spacing reached the requested unknown count.")
    tot_n, tot_u, h_used, pts, sdesc = best

    items = []
    tot_mass = 0.0
    for _, _, u_vec in pts:
        uv = np.clip(np.asarray(u_vec, dtype=float), 1e-6, None)
        uv /= np.linalg.norm(uv)
        bary = uv * uv
        bary /= bary.sum()
        ob, q = make_s4_orbit(bary)
        wr = float(uv[0] * uv[1] * uv[2] * uv[3])
        items.append((ob, q, wr))
        tot_mass += ob.size * wr
    w_scale = (1.0 / 6.0) / tot_mass
    orbs = [(ob, q, wr * w_scale) for ob, q, wr in items]
    return orbs, tot_n, tot_u, sdesc, h_used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int, help="Exactness degree on the tetrahedron")
    parser.add_argument("--r0", type=float, default=0.78, help="Outer shell depth factor (in pi/degree)")
    parser.add_argument("--dr", type=float, default=0.86, help="Inter-shell spacing factor (in pi/degree)")
    parser.add_argument("--extra-unk", type=int, default=24, help="Minimum excess S4 unknowns above M_S4")
    parser.add_argument("--iterations", type=int, default=300, help="Maximum LM iterations")
    parser.add_argument("--stag-win", type=int, default=40, help="Stagnation window in LM")
    parser.add_argument("--stag-gain", type=float, default=0.01, help="Minimum relative cost drop over stag-win")
    parser.add_argument("--pull-inside", type=float, default=0.0, help="Duffy interior margin for polish")
    parser.add_argument("--pull-iter", type=int, default=60, help="Maximum LM iterations for pull-inside polish")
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
    orbs, n_pts, n_unk, sdesc, h_used = build_staggered_s4_shells(
        args.degree,
        inv_dim,
        r0_fac=args.r0,
        dr_fac=args.dr,
        extra_unk=args.extra_unk,
    )
    x0 = prob.setup(orbs)
    r_init = float(np.linalg.norm(prob.res(x0)))
    print(
        f"start: degree={args.degree} N={n_pts} unk={n_unk}/{inv_dim} h={h_used:.4f} "
        f"r_init={r_init:.4f} shells={sdesc} setup={perf_counter() - t0:.2f}s",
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

    if args.pull_inside > 0.0:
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
            np.clip(x, lo_in, hi_in),
            max_iter=args.pull_iter,
            tol=1e-28,
            scaled=True,
            stag_win=20,
            stag_gain=0.01,
        )
        prob.bounds = orig_bounds
        res_try = math.sqrt(max(0.0, 2.0 * c_try))
        print(f"pull-inside({args.pull_inside}): res={res_try:.3e} elapsed={perf_counter() - t0:.2f}s", flush=True)
        if res_try < 1e-12 and float(x_try[nq:].min()) > 0.0:
            x = x_try
            res_norm = res_try

    if args.l2:
        solved_orbs = toc.extract_orbits(prob, x)
        l2_orbs = toc.orbit_l2_minimize(prob, solved_orbs, max_iter=args.l2_iter)
        x = prob.setup(l2_orbs)
        res_norm = float(np.linalg.norm(prob.res(x)))

    pts, wts = se.expand(S4_GROUP, prob, x)
    keep = wts > 1e-12
    pts = pts[keep]
    wts = wts[keep]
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
        "points": int(len(pts)),
        "seed": args.seed,
        "command": cmd_str,
        "res_norm": res_norm,
        "monom_err": monom_err,
        "min_w": min_w,
        "min_bary": min_b,
        "shells": sdesc,
        "h_used": h_used,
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
                f"Deterministic S4 staggered closed recursive simplicial shells on S^3_+ "
                f"(r0={args.r0}, dr={args.dr}, extra_unk={args.extra_unk}) solved directly in "
                f"the S4-invariant Dubiner basis (code/tetra_s4_shells.py)."
            ),
            "author": "Antigravity (AI-assisted)",
            "reproduce": {
                "script": "code/tetra_s4_shells.py",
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
