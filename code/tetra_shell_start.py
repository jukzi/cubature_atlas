#!/usr/bin/env python3
"""Tetrahedron rules at N = Z from a start of nested tetrahedral shells in angle space.

Picture (the 3D form of code/triangle_ring_start.py): with u_i = sqrt(lambda_i) the
tetrahedron is the positive orthant S^3_+ of the unit 3-sphere, where the equilibrium
measure is uniform, and D(u) = asin(min_i u_i) is the geodesic distance to the boundary.
The start puts the nodes on nested closed shells D = d_k and, on every shell, on nested
rings; both levels are spaced by the same length c h, h = pi / (n + 2):

* shells at d_k = (a + c k) h, k = 0, 1, ... while d_k < pi / 6 - c h / 4
  (pi / 6 is the distance of the centroid);
* a shell is four curved triangles ("faces"); face i is u_i = sin d with the other three
  coordinates cos d * v, v on the unit 2-sphere with asin(min v) >= e = asin(tan d);
  the face is cut into rings asin(min v) = e + j c h / cos d, j = 0, 1, ...;
  ring 0 is the edge net of the shell (6 edges and 4 corners shared by two faces),
  a face centre is added when the last ring is more than c h / 2 (metric) away from it;
* the nodes are shared out among all rings in proportion to their length (largest
  remainder on the orbit granularity: 6 nodes per extra edge segment, 12 per face-ring
  orbit) so that the total is N = Z (raised by at most a few nodes to an orbit count),
  and placed equally spaced on every ring; the centroid is taken if pi/6 - d_last > c h / 2.

Default constants are derived, not fitted to the atlas: c = ((pi^2 / 8) / Z)^(1/3) / h is
the edge of a cube of the volume per node in angle space (vol S^3_+ = pi^2 / 8), so the
spacing between shells, between rings and along rings is the same; a = j_{0,1} c / pi
is the first zero of the Bessel function J_0 in units of the shell spacing, the 1D
Gauss node of the measure D dD that the equilibrium measure has next to a face
(the same argument that gives 0.73 h for the triangle).

The start is Td symmetric. For the chiral group T (A4) a twist breaks the mirror symmetry:
every ring is rotated by the fraction --twist of its node spacing, the edge nodes are
moved off the mirror plane by --edge-twist times the spacing. A4 needs more unknowns per
node than the 12-orbits give (4 per 12 nodes, M_A4 > Z / 3): the fewest extra 4-orbits on the
3-fold axes (2 unknowns per 4 nodes) are put into the largest gaps of the axis until the
unknowns reach the invariant equations. --relax K moves every orbit K steps along its shell
under Riesz repulsion |x - y|^-4 of all nodes (a deterministic smoothing of the arrangement
inside the shells; the shell distances stay). One deterministic solve with
code/cubature_generic.py (symmetry chiral = A4 or full = Td), no random numbers.

Results (2026-12-11): at N = Z (degrees 15 to 33) almost never a rule; at N = Z + 6 % the
A4 solve converges reliably (25 / 868, 31 / 1585, 35 / 2235 within minutes; 49 / 5856,
51 / 6573 within 30 minutes). The Td start (--symmetry full) needs about Z + 40 %.

Usage:
    python code/tetra_shell_start.py --degree 33 --out rules/minimal_pointcount_for_degree_n_PI/tetra
    python code/tetra_shell_start.py --degree 33 --start-out start33.json --no-solve
"""
import argparse
import itertools
import json
import math
import os
import shlex
import sys
import time

# Restrict the solver command to one CPU before NumPy loads BLAS.
# When imported, preserve the host application's explicit settings.
for _blas_env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                      "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    if __name__ == "__main__":
        os.environ[_blas_env_var] = "1"
    else:
        os.environ.setdefault(_blas_env_var, "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubature_generic as cg
from rule_io import unpack_rule, dumps_rule

CENTROID_3D = math.pi / 6.0
CENTROID_2D = math.asin(1.0 / math.sqrt(3.0))
J01 = 2.404825557695773


def ring2_length(psi):
    """Length of the 2D ring asin(min v) = psi on the unit 2-sphere octant (all three sides)."""
    t = math.tan(psi)
    if t >= 1.0 / math.sqrt(2.0):
        return 0.0
    return 3.0 * math.cos(psi) * (math.pi / 2.0 - 2.0 * math.asin(t))


def ring2_points(psi, count, shift):
    """count points on the 2D ring at psi, equally spaced in arc length, starting at the
    fraction shift of a spacing after the corner next to vertex 0 (v_1 = v_2 = sin psi).
    Return unit vectors v (3 components)."""
    t = math.tan(psi)
    phi0 = math.asin(min(t, 1.0 / math.sqrt(2.0)))
    width = math.pi / 2.0 - 2.0 * phi0
    pts = []
    for j in range(count):
        pos = 3.0 * ((j + shift) / count % 1.0)
        side = int(math.floor(pos + 1e-12))
        if side > 2:
            side = 2
        frac = pos - side
        phi = phi0 + width * frac
        base = np.array([math.cos(psi) * math.cos(phi), math.cos(psi) * math.sin(phi), math.sin(psi)])
        # side 0 runs on v_2 = sin psi from v_1 = sin psi (phi = phi0) towards v_0 = sin psi
        pts.append(np.roll(base, side))
    return pts


def parity(perm):
    """0 for an even permutation, 1 for an odd one."""
    inv = sum(1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j])
    return inv % 2


def shell_geometry(d):
    """Return (edge length, ring 2D distances unused) basics of shell d."""
    sd = math.sin(d)
    r = math.sqrt(max(1e-300, 1.0 - 2.0 * sd * sd))
    phi0 = math.asin(min(1.0, sd / r))
    edge_len = r * (math.pi / 2.0 - 2.0 * phi0)
    return sd, r, phi0, edge_len


def build_curves(degree, a, c, centre_frac=0.5, ring_c=None):
    """All shells and rings of the start. Return a list of curve dicts and fixed node counts."""
    h = math.pi / (degree + 2)
    step = c * h
    ring_step = (ring_c if ring_c is not None else c) * h
    curves = []
    fixed = 0
    shells = []
    k = 0
    while True:
        d = (a + c * k) * h
        if d >= CENTROID_3D - 0.25 * step:
            break
        shells.append(d)
        k = k + 1
    for si, d in enumerate(shells):
        sd, r, phi0, edge_len = shell_geometry(d)
        cd = math.cos(d)
        # edge net: 4 corners (fixed) + 6 edges of edge_len each
        fixed = fixed + 4
        curves.append({"kind": "edge", "shell": si, "d": d, "length": 6.0 * edge_len, "unit": 6})
        e = math.asin(min(1.0, math.tan(d)))
        j = 1
        last_psi = e
        while True:
            psi = e + j * ring_step / cd
            if psi >= CENTROID_2D - 0.25 * ring_step / cd:
                break
            length = 4.0 * cd * ring2_length(psi)
            curves.append({"kind": "ring", "shell": si, "d": d, "psi": psi, "j": j, "length": length, "unit": 12})
            last_psi = psi
            j = j + 1
        centre = (CENTROID_2D - last_psi) * cd > centre_frac * ring_step
        curves.append({"kind": "centre", "shell": si, "d": d, "on": bool(centre)})
        if centre:
            fixed = fixed + 4
    centroid = (not shells) or (CENTROID_3D - shells[-1] > centre_frac * step)
    return shells, curves, fixed, bool(centroid)


def apportion(total_units, curves):
    """Share total_units (in units of 6 nodes) among the curves in proportion to the length.

    An edge net takes 1 unit per extra edge segment, a face ring 2 units (12 nodes) per orbit.
    Greedy largest remainder: start from the floors, then give a unit to the curve with the
    largest deficit (ideal - current) per granule that still fits."""
    var = [cv for cv in curves if cv["kind"] in ("edge", "ring")]
    lengths = np.array([cv["length"] for cv in var])
    ideal = total_units * lengths / lengths.sum()
    gran = np.array([cv["unit"] // 6 for cv in var])
    counts = np.floor(ideal / gran) * gran
    rest = total_units - int(counts.sum())
    while rest > 0:
        deficit = (ideal - counts) / gran
        deficit[gran > rest] = -np.inf
        idx = int(np.argmax(deficit))
        counts[idx] = counts[idx] + gran[idx]
        rest = rest - int(gran[idx])
    for cv, units in zip(var, counts):
        cv["units"] = int(units)
    return curves


def build_start(degree, extra=0, a=None, c=None, twist=0.0, edge_twist=0.0, centre_frac=0.5, chiral=True, axis=0, ring_c=None, relax=0):
    """Start nodes (barycentric, all of them) for N = Z + extra (raised to an orbit count)."""
    z = cg.counting_value("simplex", 3, degree)
    target = z + extra
    h = math.pi / (degree + 2)
    iso = ((math.pi ** 2 / 8.0) / target) ** (1.0 / 3.0) / h
    if c is None:
        c = iso
    if ring_c is None:
        ring_c = iso
    if a is None:
        a = J01 * c / math.pi
    shells, curves, fixed, centroid = build_curves(degree, a, c, centre_frac, ring_c)
    fixed = fixed + 4 * axis
    perms = [p for p in itertools.permutations(range(4)) if (not chiral) or parity(p) == 0]
    rest = target - fixed - (1 if centroid else 0)
    if rest % 2 == 1:
        # odd count: the centroid flips the parity
        centroid = not centroid
        rest = target - fixed - (1 if centroid else 0)
    # an even rest that is no multiple of 6: one or two more axis 4-orbits (4 = -2, 8 = +2 mod 6)
    more = {0: 0, 4: 1, 2: 2}[rest % 6]
    axis = axis + more
    rest = rest - 4 * more
    apportion(rest // 6, curves)
    seeds = []
    for si, d in enumerate(shells):
        sd, r, phi0, edge_len = shell_geometry(d)
        cd = math.cos(d)
        u_hi = math.sqrt(max(0.0, 1.0 - 3.0 * sd * sd))
        seeds.append(np.array([u_hi, sd, sd, sd]))
        edge = [cv for cv in curves if cv["kind"] == "edge" and cv["shell"] == si][0]
        m = edge["units"] + 1
        spacing_edge = edge_len / m
        # edge between corners 0 and 1 (u_2 = u_3 = sin d); the rotation (01)(23) maps t to m - t
        for t in range(1, m // 2 + 1):
            phi = phi0 + (math.pi / 2.0 - 2.0 * phi0) * t / m
            u = np.array([r * math.cos(phi), r * math.sin(phi), sd, sd])
            if edge_twist != 0.0 and 2 * t != m:
                delta = edge_twist * spacing_edge
                u[2] = sd + delta / 2.0
                u[3] = max(sd - delta / 2.0, 1e-6)
                u = u / np.linalg.norm(u)
            seeds.append(u)
        for cv in curves:
            if cv["shell"] != si or cv["kind"] != "ring":
                continue
            count = cv["units"] // 2 * 3
            if count == 0:
                continue
            shift = 0.5 * (cv["j"] % 2) + twist
            for v in ring2_points(cv["psi"], count, shift):
                seeds.append(np.array([sd, cd * v[0], cd * v[1], cd * v[2]]))
        centre = [cv for cv in curves if cv["kind"] == "centre" and cv["shell"] == si][0]
        if centre["on"]:
            seeds.append(np.array([sd] + [cd / math.sqrt(3.0)] * 3))
    if centroid:
        seeds.append(np.full(4, 0.5))
    seeds.extend(axis_nodes(seeds, axis))
    if relax > 0:
        seeds = relax_seeds(seeds, perms, relax, c * h)
    nodes = []
    seen = set()
    for u in seeds:
        for perm in perms:
            img = u[list(perm)]
            key = tuple(np.round(img, 9))
            if key not in seen:
                seen.add(key)
                nodes.append(img)
    nodes = np.array(nodes)
    bary = nodes * nodes
    bary = bary / bary.sum(axis=1, keepdims=True)
    info = {
        "Z": z,
        "N": len(bary),
        "a": a,
        "c": c,
        "shells": [d / h for d in shells],
        "centroid": centroid,
    }
    per_shell = []
    for si in range(len(shells)):
        cnt = 4
        for cv in curves:
            if cv["shell"] != si:
                continue
            if cv["kind"] == "edge":
                cnt = cnt + 6 * cv["units"]
            elif cv["kind"] == "ring":
                cnt = cnt + 6 * cv["units"]
            elif cv["on"]:
                cnt = cnt + 4
        per_shell.append(cnt)
    info["per_shell"] = per_shell
    return bary, info


def axis_angle(u):
    """Position of a node on the 3-fold axis through vertex 0: angle from vertex 0 (0) to the centre of face 0 (pi/2 + asin(1/sqrt3)...)."""
    return math.atan2(math.sqrt(max(0.0, 1.0 - u[0] * u[0])), u[0])


AXIS_END = math.atan2(1.0, 0.0)


def axis_nodes(seeds, count):
    """count extra nodes on the 3-fold axis u = (cos t, sin t / sqrt3 (1, 1, 1)), t in (0, pi/2):
    one by one into the middle of the largest gap between the axis nodes already there
    (shell corners, face centres, centroid; the ends t = 0 and t = pi/2 lie on the boundary)."""
    ts = []
    for u in seeds:
        if abs(u[1] - u[2]) < 1e-12 and abs(u[2] - u[3]) < 1e-12:
            ts.append(axis_angle(u))
    out = []
    for _ in range(count):
        grid = sorted([0.0, AXIS_END] + ts)
        gaps = np.diff(grid)
        j = int(np.argmax(gaps))
        t = 0.5 * (grid[j] + grid[j + 1])
        ts.append(t)
        s = math.sin(t) / math.sqrt(3.0)
        out.append(np.array([math.cos(t), s, s, s]))
    return out


def relax_seeds(seeds, perms, steps, spacing, power=4.0):
    """Tangential relaxation of the start on its shells: Riesz repulsion |x - y|^-power between all nodes
    (chord distance in u-space, neighbours within 2.5 spacings), each orbit representative moves only along
    its shell (the coordinates at the shell distance stay fixed, the others move on the sphere); orbits on
    an axis of the group and the centroid stay where they are. Deterministic, symmetric by construction."""
    reps = []
    for u in seeds:
        imgs = [u[list(p)] for p in perms]
        dup = False
        for r in reps:
            if min(np.linalg.norm(r - q) for q in imgs) < 1e-9:
                dup = True
                break
        if not dup:
            reps.append(np.array(u, dtype=float))
    reps = np.array(reps)
    perm_idx = [list(p) for p in perms]
    free = []
    active = []
    for r in reps:
        imgs = np.array([r[p] for p in perm_idx])
        stab = int(np.sum(np.linalg.norm(imgs - r[None, :], axis=1) < 1e-9))
        m = r.min()
        act = np.abs(r - m) < 1e-9
        free.append(stab == 1)
        active.append(act)
    free = np.array(free)
    cutoff = 2.5 * spacing
    for _ in range(steps):
        allpts = np.concatenate([reps[:, p] for p in perm_idx], axis=0)
        nrep = len(reps)
        forces = np.zeros_like(reps)
        for i in range(nrep):
            if not free[i]:
                continue
            diff = reps[i][None, :] - allpts
            dist = np.linalg.norm(diff, axis=1)
            mask = (dist > 1e-12) & (dist < cutoff)
            forces[i] = (diff[mask] / (dist[mask] ** (power + 2))[:, None]).sum(axis=0)
        step_len = []
        for i in range(nrep):
            if not free[i]:
                continue
            f = forces[i].copy()
            f[active[i]] = 0.0
            x = reps[i].copy()
            x[active[i]] = 0.0
            nx = np.linalg.norm(x)
            if nx > 0:
                f = f - (f @ x) / (nx * nx) * x
            forces[i] = f
            step_len.append(np.linalg.norm(f))
        if not step_len:
            break
        scale = 0.05 * spacing / max(np.median(step_len), 1e-300)
        for i in range(nrep):
            if not free[i]:
                continue
            r = reps[i]
            m = r[active[i]][0]
            rest = r.copy()
            rest[active[i]] = 0.0
            norm_rest = math.sqrt(max(0.0, 1.0 - np.sum(active[i]) * m * m))
            move = forces[i] * scale
            cap = 0.2 * spacing
            if np.linalg.norm(move) > cap:
                move = move * cap / np.linalg.norm(move)
            rest = rest + move
            rest[active[i]] = 0.0
            rest = np.maximum(rest, 0.0)
            rest = rest / np.linalg.norm(rest) * norm_rest
            # stay on this shell: no other coordinate below the shell value
            low = (~active[i]) & (rest < m + 1e-6)
            if np.any(low):
                rest[low] = m + 1e-6
                tmp = rest.copy()
                tmp[active[i]] = 0.0
                tmp[~low & ~active[i]] *= math.sqrt(max(0.0, norm_rest ** 2 - np.sum(rest[low] ** 2))) / max(np.linalg.norm(tmp[~low & ~active[i]]), 1e-300)
                rest = tmp
            rest[active[i]] = m
            reps[i] = rest
    return list(reps)


def representatives(bary, group_transforms):
    """One representative (lambda_1, lambda_2, lambda_3) per orbit of the group; the start must be invariant."""
    pts = bary[:, 1:]
    index = {}
    for idx, p in enumerate(pts):
        index[tuple(np.round(p, 8))] = idx
    used = np.zeros(len(pts), dtype=bool)
    reps = []
    for idx in range(len(pts)):
        if used[idx]:
            continue
        p = pts[idx]
        reps.append(p)
        for tr in group_transforms:
            img = tr.linear @ p + tr.translation
            hit = index.get(tuple(np.round(img, 8)))
            if hit is None:
                dist = np.linalg.norm(pts - img[None, :], axis=1)
                near = np.where(dist < 1e-7)[0]
                if len(near) == 0:
                    raise ValueError("start is not invariant under the group")
                hit = near[0]
            used[hit] = True
    return reps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--extra", type=int, default=0, help="target N = Z + extra (raised to an orbit count)")
    parser.add_argument("--symmetry", default="chiral", choices=["chiral", "full"])
    parser.add_argument("--first", type=float, default=None, help="first shell distance in units of h (default j01 c / pi)")
    parser.add_argument("--spacing", type=float, default=None, help="shell and ring spacing c in units of h (default isotropic)")
    parser.add_argument("--ring-spacing", type=float, default=None, help="ring spacing on the shells in units of h (default isotropic)")
    parser.add_argument("--relax", type=int, default=60, help="steps of tangential Riesz relaxation on the shells")
    parser.add_argument("--twist", type=float, default=0.25, help="ring rotation in node spacings (chiral only)")
    parser.add_argument("--edge-twist", type=float, default=0.25, help="edge nodes off the mirror plane, in node spacings (chiral only)")
    parser.add_argument("--extra-unknowns", type=int, default=0, help="unknowns required above the number of invariant equations")
    parser.add_argument("--out", default=None, help="output JSON file or directory for the rule")
    parser.add_argument("--start-out", default=None, help="write the start and the result here")
    parser.add_argument("--no-solve", action="store_true")
    args = parser.parse_args()
    degree = args.degree
    twist = args.twist if args.symmetry == "chiral" else 0.0
    edge_twist = args.edge_twist if args.symmetry == "chiral" else 0.0
    base_basis = cg.SimplexBasis(3, degree)
    group_transforms, sym_basis = cg.prepare_symmetry(base_basis, args.symmetry)
    # fewest extra axis nodes (4-orbits, 2 unknowns per 4 nodes instead of 4 per 12) that give
    # at least as many unknowns as invariant moment equations
    axis = 0
    while True:
        bary, info = build_start(degree, args.extra, args.first, args.spacing, twist, edge_twist,
                                 chiral=args.symmetry == "chiral", axis=axis, ring_c=args.ring_spacing,
                                 relax=args.relax)
        reps = representatives(bary, group_transforms)
        orbits = cg._initialize_simplex_orbits_from_points(reps, group_transforms)
        num_points = sum(orb.size for orb in orbits)
        unknowns = sum(orb.spatial_dof + 1 for orb in orbits)
        if unknowns >= sym_basis.num_basis + args.extra_unknowns or axis > 200:
            break
        axis = axis + 1
    info["axis_added"] = axis
    cg.log_message(
        f"degree {degree} symmetry {args.symmetry} Z={info['Z']} N={num_points} a={info['a']:.4f} c={info['c']:.4f} "
        f"shells={len(info['shells'])} per shell: {' '.join(str(x) for x in info['per_shell'])} "
        f"centroid={int(info['centroid'])} axis+={axis} orbits={len(orbits)} unknowns={unknowns} M_G={sym_basis.num_basis}"
    )
    command = "python code/tetra_shell_start.py " + shlex.join(
        ["--degree", str(degree), "--extra", str(args.extra), "--symmetry", args.symmetry]
        + (["--first", str(args.first)] if args.first is not None else [])
        + (["--spacing", str(args.spacing)] if args.spacing is not None else [])
        + (["--ring-spacing", str(args.ring_spacing)] if args.ring_spacing is not None else [])
        + (["--relax", str(args.relax)] if args.relax else [])
        + (["--twist", str(args.twist), "--edge-twist", str(args.edge_twist)] if args.symmetry == "chiral" else [])
    )
    record = dict(info)
    record.update({"degree": degree, "symmetry": args.symmetry, "command": command,
                   "start_nodes": bary[:, 1:].tolist(), "unknowns": unknowns, "M_G": sym_basis.num_basis})
    if args.no_solve:
        if args.start_out:
            with open(args.start_out, "w", encoding="utf-8") as handle:
                json.dump(record, handle)
        return 0
    started = time.time()
    solution = cg.solve_from_single_start(sym_basis, orbits)
    elapsed = time.time() - started
    record["time"] = elapsed
    record["quality"] = None if solution is None else solution.quality
    if solution is not None:
        record["nodes"] = np.asarray(solution.nodes).tolist()
        record["weights"] = np.asarray(solution.weights).tolist()
    if args.start_out:
        with open(args.start_out, "w", encoding="utf-8") as handle:
            if "weights" in record:
                handle.write(dumps_rule(record))
            else:
                json.dump(record, handle)
    if solution is None:
        cg.log_message(f"no rule ({elapsed:.1f}s)")
        return 1
    output_path, rule_id, monomial_err = cg.save_atlas_rule_json(
        args.out, "simplex", 3, degree, solution, args.symmetry, command
    )
    if output_path is None:
        cg.log_message(f"REJECTED {rule_id}: residual {monomial_err:.2e} ({elapsed:.1f}s)")
        return 1
    with open(output_path, "r", encoding="utf-8") as handle:
        rule = unpack_rule(json.load(handle))
    rule["method"] = (
        "Start of nested tetrahedral shells in square-root barycentric angle space (shells at distance "
        "(a + c k) pi / (n + 2) from the boundary, each shell cut into nested rings with the same spacing c, "
        "nodes shared out in proportion to the ring length, equally spaced on each ring; c from the volume "
        "per node, a = j_{0,1} c / pi; extra 4-orbits on the 3-fold axes for enough unknowns; tangential "
        "Riesz relaxation on the shells), one solve with code/cubature_generic.py "
        "(variable projection, geodesic LM, boundary penalty)"
    )
    rule["reproduce"]["script"] = "code/tetra_shell_start.py"
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(dumps_rule(rule).rstrip("\n"))
        handle.write("\n")
    cg.log_message(
        f"{solution.quality} {rule_id} residual {monomial_err:.2e} "
        f"bdist {solution.boundary_distance:.2e} -> {output_path} ({elapsed:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
