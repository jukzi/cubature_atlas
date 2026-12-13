#!/usr/bin/env python3
"""C3 triangle rules at N = Z from a start of nested triangles (rings) in angle space.

Observation (PI triangle rules of the atlas near Z): with s_i = sqrt(lambda_i) the
triangle is the positive octant of the unit sphere, where the equilibrium measure is
uniform. The nodes lie on nested triangles ("rings"): ring k is the curve
min_i arcsin(s_i) = d_k with d_k close to (0.75 + 0.96 k) h, h = pi / (n + 2), and
ring k holds about L_k / h nodes, L_k its length on the sphere. The corner
tensor grid of code/triangle_row_tensor_start.py is the same picture near the vertices.

Start: rings at d_k = (first_row + spacing * k) h inside the octant. The orbits for
N = Z (rounded up to a C3 count) are shared out among the rings in proportion to
the ring length (largest remainder method): some rings get one orbit fewer than
others; nothing is cut at the vertices. On each ring the 3 m points of its m orbits
are equally spaced in arc length, one of them at each corner of the ring.
The centroid is added if N = 1 mod 3. One deterministic solve with
code/cubature_generic.py (symmetry chiral = C3), no ladder, no random numbers.

The ring length on the sphere: the side of ring k along edge i is the arc of the
circle s_i = sin d between the two corners where another D equals d; its length is
cos d (pi / 2 - 2 asin(tan d)).

Usage:
    python code/triangle_ring_start.py --degree 53 --out rules/minimal_pointcount_for_degree_n_PI/triangle
    python code/triangle_ring_start.py --degree 53 --start-out start53.json --no-solve
"""
import argparse
import json
from rule_io import unpack_rule, dumps_rule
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

CENTROID_DISTANCE = math.asin(1.0 / math.sqrt(3.0))


def ring_side_length(d):
    """Length on the sphere of one side of the ring min_i arcsin(s_i) = d."""
    t = math.tan(d)
    if t >= 1.0 / math.sqrt(2.0):
        return 0.0
    return math.cos(d) * (math.pi / 2.0 - 2.0 * math.asin(t))


def ring_distances(degree, first_row, spacing):
    """Distances d_k of the rings to the boundary (angle space), all inside the octant."""
    h = math.pi / (degree + 2)
    out = []
    k = 0
    while True:
        d = (first_row + spacing * k) * h
        if d >= CENTROID_DISTANCE:
            break
        out.append(d)
        k = k + 1
    return out


def apportion(total, lengths):
    """Largest remainder method: integers proportional to lengths with the given sum."""
    lengths = np.asarray(lengths, dtype=float)
    ideal = total * lengths / lengths.sum()
    counts = np.floor(ideal).astype(int)
    rest = total - int(counts.sum())
    order = np.argsort(-(ideal - counts), kind="stable")
    for idx in order[:rest]:
        counts[idx] = counts[idx] + 1
    return counts


def ring_points(d, orbits):
    """Sphere points (s1, s2, s3) of one ring side (edge 1): one representative per C3 orbit.

    Point j sits at arc fraction j / orbits from the corner where D_1 = D_3 = d; the
    C3 images fill the other two sides, so the corners are taken exactly once.
    """
    t = math.tan(d)
    phi0 = math.asin(min(t, 1.0 / math.sqrt(2.0)))
    width = math.pi / 2.0 - 2.0 * phi0
    pts = []
    for j in range(orbits):
        phi = phi0 + width * j / orbits
        s1 = math.sin(d)
        s2 = math.cos(d) * math.cos(phi)
        s3 = math.cos(d) * math.sin(phi)
        pts.append((s1, s2, s3))
    return pts


def ring_points_full(d, count):
    """All sphere points of one ring: count points equally spaced in arc length around the whole ring,
    the first at the ring corner next to vertex 2 (s_1 = s_3 = sin d). That corner lies on the mirror
    axis lambda_1 = lambda_3 of the symmetry "central", so the set is mirror symmetric."""
    t = math.tan(d)
    phi0 = math.asin(min(t, 1.0 / math.sqrt(2.0)))
    width = math.pi / 2.0 - 2.0 * phi0
    pts = []
    for j in range(count):
        pos = 3.0 * j / count
        side = int(math.floor(pos + 1e-12))
        if side > 2:
            side = 2
        u = pos - side
        phi = phi0 + width * u
        base = np.array([math.sin(d), math.cos(d) * math.cos(phi), math.cos(d) * math.sin(phi)])
        pts.append(np.roll(base, side))
    return pts


def build_start_points(degree, extra=0, first_row=0.75, spacing=0.96):
    """Start for the symmetries central (C2) and none: exactly N = Z + extra nodes.

    The centroid is taken if N = 1 mod 3 (as for C3); the other N nodes are shared out among the rings
    in proportion to the ring length (largest remainder), equally spaced on each ring.
    Return (Z, N, centroid, ring distances, nodes per ring, barycentric nodes)."""
    z = cg.counting_value("simplex", 2, degree)
    target = z + extra
    centroid = 1 if target % 3 == 1 else 0
    dists = ring_distances(degree, first_row, spacing)
    lengths = [ring_side_length(d) for d in dists]
    counts = apportion(target - centroid, lengths)
    bary = []
    for d, m in zip(dists, counts):
        for p in ring_points_full(d, int(m)):
            bary.append(p * p)
    if centroid:
        bary.append(np.array([1.0, 1.0, 1.0]) / 3.0)
    return z, target, centroid, dists, counts, np.array(bary)


def axis_point(theta):
    """Barycentric point on the mirror axis lambda_1 = lambda_3 at angle theta (0: edge midpoint, pi/2: vertex 2)."""
    s = np.array([math.cos(theta) / math.sqrt(2.0), math.sin(theta), math.cos(theta) / math.sqrt(2.0)])
    return s * s


def build_start_central(degree, num_equations, extra=0, first_row=0.75, spacing=0.96):
    """Start for the mirror symmetry central (lambda_1 <-> lambda_3) with exactly N = Z + extra nodes.

    A pair of mirror images has 3 unknowns, a node on the axis 2. N nodes with a nodes on the axis
    have 3 N / 2 + a / 2 unknowns, so at N = Z the rule needs a >= 2 M_G - 3 N axis nodes (about n / 2).
    Rings as for C3, each with an even count, so both points where it crosses the axis are nodes
    (if a is smaller, the innermost rings get an odd count and keep only the crossing at the corner);
    the centroid if needed for the parity; the remaining axis nodes go one by one into the middle of
    the largest gap between axis nodes (in the angle along the axis). The pairs are shared out among the
    rings in proportion to the ring length (largest remainder).
    Return (Z, N, centroid, ring distances, nodes per ring, barycentric nodes)."""
    z = cg.counting_value("simplex", 2, degree)
    target = z + extra
    axis = max(0, 2 * num_equations - 3 * target)
    if (target - axis) % 2 == 1:
        axis = axis + 1
    dists = ring_distances(degree, first_row, spacing)
    rings = len(dists)
    centroid = 1 if (axis - 2 * rings) % 2 == 1 else 0
    free = axis - 2 * rings - centroid
    odd = 0
    if free < 0:
        odd = -free
        free = 0
    lengths = [ring_side_length(d) for d in dists]
    pairs_total = (target - axis) // 2
    # each ring already holds its axis crossings; the pairs are the other nodes
    pairs = apportion(pairs_total, lengths)
    counts = []
    bary = []
    thetas = []
    for k, (d, p) in enumerate(zip(dists, pairs)):
        keep_far = k < rings - odd
        m = 2 * int(p) + (2 if keep_far else 1)
        counts.append(m)
        for q in ring_points_full(d, m):
            bary.append(q * q)
        thetas.append(math.acos(min(1.0, math.sqrt(2.0) * math.sin(d))))
        if keep_far:
            thetas.append(d)
    if centroid:
        bary.append(np.array([1.0, 1.0, 1.0]) / 3.0)
        thetas.append(math.asin(1.0 / math.sqrt(3.0)))
    for _ in range(free):
        grid = sorted([0.0] + thetas + [math.pi / 2.0])
        gaps = np.diff(grid)
        j = int(np.argmax(gaps))
        theta = 0.5 * (grid[j] + grid[j + 1])
        thetas.append(theta)
        bary.append(axis_point(theta))
    return z, target, centroid, dists, counts, np.array(bary)


def representatives(bary, symmetry):
    """One start point (lambda_2, lambda_3) per orbit of the symmetry central (lambda_1 <-> lambda_3) or none."""
    out = []
    for lam in bary:
        if symmetry == "central" and lam[0] < lam[2] - 1e-12:
            continue
        out.append(np.array([lam[1], lam[2]]))
    return out


def start_nodes(bary, centroid):
    """All start nodes (lambda_2, lambda_3), the C3 images of every representative."""
    out = []
    for row in bary:
        for shift in range(3):
            lam = np.roll(row, shift)
            out.append([float(lam[1]), float(lam[2])])
    if centroid:
        out.append([1.0 / 3.0, 1.0 / 3.0])
    return out


def build_start(degree, extra=0, first_row=0.75, spacing=0.96):
    """Return (Z, N, centroid, ring distances, orbits per ring, sphere representatives)."""
    z = cg.counting_value("simplex", 2, degree)
    target = z + extra
    if target % 3 == 2:
        target = target + 1
    centroid = target % 3
    orbits_total = target // 3
    dists = ring_distances(degree, first_row, spacing)
    lengths = [ring_side_length(d) for d in dists]
    counts = apportion(orbits_total, lengths)
    reps = []
    for d, m in zip(dists, counts):
        reps.extend(ring_points(d, int(m)))
    return z, target, centroid, dists, counts, np.array(reps)


def hex_patch(boundary, orbits, centroid, spacing0):
    """C3 orbit representatives of a triangular lattice around the centroid, inside min_i D_i > boundary.

    The lattice lies in the tangent plane of the sphere at the centroid (gnomonic map back to the sphere);
    it is centred on a lattice point if the centroid is a node, otherwise on the middle of a lattice
    triangle, so that it is C3 symmetric in both cases. The spacing starts at spacing0 and is lowered in
    steps of 0.1 % until the patch holds the orbits; surplus orbits are removed farthest from the centroid."""
    if orbits <= 0:
        return []
    s0 = np.ones(3) / math.sqrt(3.0)
    e1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    e2 = np.cross(s0, e1)
    shift = np.zeros(2) if centroid else np.array([0.5, 0.5 / math.sqrt(3.0)])
    spacing = spacing0
    for _ in range(2000):
        reps = []
        radius = math.pi / 2.0
        kmax = int(radius / spacing) + 2
        for i in range(-kmax, kmax + 1):
            for j in range(-kmax, kmax + 1):
                xy = (np.array([i + 0.5 * j, j * math.sqrt(3.0) / 2.0]) + shift) * spacing
                if np.hypot(xy[0], xy[1]) < 1e-12:
                    continue
                q = s0 + xy[0] * e1 + xy[1] * e2
                q = q / np.linalg.norm(q)
                if np.min(q) <= 0.0 or np.min(np.arcsin(q)) <= boundary:
                    continue
                k = int(np.argmax(q))
                rep = np.roll(q, 2 - k)
                images = [np.roll(rep, t) for t in range(3)]
                if all(min(np.linalg.norm(im - o) for im in images) > 1e-9 for o in reps):
                    reps.append(rep)
        if len(reps) >= orbits:
            reps = np.array(reps)
            dist = np.arccos(np.clip(reps @ s0, -1.0, 1.0))
            order = np.argsort(dist, kind="stable")
            return [reps[i] for i in sorted(order[:orbits])]
        spacing = spacing * 0.999
    raise ValueError("hexagonal patch: not enough orbits")


def build_start_hex(degree, extra=0, first_row=0.75, spacing=0.96, fraction=0.6):
    """Like build_start, but only the rings with d < fraction * D_centroid stay rings; the orbits that the
    apportionment gives to the inner rings go into a triangular lattice around the centroid (hex_patch)."""
    z = cg.counting_value("simplex", 2, degree)
    target = z + extra
    if target % 3 == 2:
        target = target + 1
    centroid = target % 3
    orbits_total = target // 3
    h = math.pi / (degree + 2)
    dists = ring_distances(degree, first_row, spacing)
    lengths = [ring_side_length(d) for d in dists]
    counts = apportion(orbits_total, lengths)
    outer = [k for k, d in enumerate(dists) if d < fraction * CENTROID_DISTANCE]
    reps = []
    for k in outer:
        reps.extend(ring_points(dists[k], int(counts[k])))
    inner_orbits = int(sum(counts[k] for k in range(len(dists)) if k not in outer))
    last = dists[outer[-1]] if outer else 0.0
    boundary = last + 0.5 * spacing * h
    lattice = h * math.sqrt(2.0 * math.sqrt(3.0) / math.pi)
    reps.extend(hex_patch(boundary, inner_orbits, centroid, lattice))
    shown = [int(counts[k]) for k in outer] + [inner_orbits]
    return z, target, centroid, [dists[k] for k in outer], np.array(shown), np.array(reps)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--extra", type=int, default=0, help="target N = Z + extra (rounded up to a C3 count)")
    parser.add_argument("--symmetry", default="chiral", choices=["chiral", "central", "none"],
                        help="chiral (C3, N rounded up to a C3 count), central (C2 mirror) or none (N = Z + extra)")
    parser.add_argument("--first-row", type=float, default=0.75, help="distance of ring 0 in units of h")
    parser.add_argument("--spacing", type=float, default=0.96, help="ring spacing in units of h")
    parser.add_argument("--hex-centre", type=float, default=None,
                        help="keep only the rings with d < this fraction of the centroid distance, "
                             "the rest as a triangular lattice around the centroid")
    parser.add_argument("--fitted", action="store_true",
                        help="first row and ring spacing from the fit to the atlas rules of degree 20-103 (2026-12-04): "
                             "first row 0.735 - 1.78 / (n + 2), spacing sqrt(3 / pi) - 0.70 / (n + 2)")
    parser.add_argument("--out", default=None, help="output JSON file or directory for the rule")
    parser.add_argument("--start-out", default=None, help="write the start (barycentric nodes) and the result here")
    parser.add_argument("--no-solve", action="store_true", help="only build and write the start")
    args = parser.parse_args()
    if args.fitted:
        args.first_row = round(0.735 - 1.78 / (args.degree + 2), 6)
        args.spacing = round(math.sqrt(3.0 / math.pi) - 0.70 / (args.degree + 2), 6)

    degree = args.degree
    symmetry = args.symmetry
    if symmetry == "chiral":
        if args.hex_centre is None:
            z, target, centroid, dists, counts, reps = build_start(degree, args.extra, args.first_row, args.spacing)
        else:
            z, target, centroid, dists, counts, reps = build_start_hex(
                degree, args.extra, args.first_row, args.spacing, args.hex_centre
            )
        bary = reps * reps
        points = [row[1:] for row in bary]
        if centroid:
            points.append(np.array([1.0 / 3.0, 1.0 / 3.0]))
        ring_text = " ".join(str(3 * int(m)) for m in counts)
        all_nodes = start_nodes(bary, centroid)
    elif symmetry == "central":
        base_basis = cg.SimplexBasis(2, degree)
        _, central_basis = cg.prepare_symmetry(base_basis, "central")
        z, target, centroid, dists, counts, bary = build_start_central(
            degree, central_basis.num_basis, args.extra, args.first_row, args.spacing
        )
        points = representatives(bary, symmetry)
        ring_text = " ".join(str(int(m)) for m in counts)
        all_nodes = [[float(lam[1]), float(lam[2])] for lam in bary]
    else:
        z, target, centroid, dists, counts, bary = build_start_points(degree, args.extra, args.first_row, args.spacing)
        points = representatives(bary, symmetry)
        ring_text = " ".join(str(int(m)) for m in counts)
        all_nodes = [[float(lam[1]), float(lam[2])] for lam in bary]
    base_basis = cg.SimplexBasis(2, degree)
    group_transforms, sym_basis = cg.prepare_symmetry(base_basis, symmetry)
    orbits = cg._initialize_simplex_orbits_from_points(points, group_transforms)
    num_points = sum(orb.size for orb in orbits)
    cg.log_message(
        f"degree {degree} symmetry {symmetry} Z={z} N={num_points} rings={len(dists)} points per ring: {ring_text}"
        f" centroid={centroid} M_G={sym_basis.num_basis}"
    )
    command = "python code/triangle_ring_start.py " + shlex.join(
        ["--degree", str(degree), "--extra", str(args.extra)]
        + (["--symmetry", symmetry] if symmetry != "chiral" else [])
        + (["--hex-centre", str(args.hex_centre)] if args.hex_centre is not None else [])
        + ["--first-row", str(args.first_row),
         "--spacing", str(args.spacing)]
    )
    record = {
        "degree": degree,
        "Z": z,
        "N": num_points,
        "ring_distances_h": [d / (math.pi / (degree + 2)) for d in dists],
        "points_per_ring": ring_text.split(),
        "symmetry": symmetry,
        "centroid": centroid,
        "command": command,
        "start_nodes": all_nodes,
    }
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
        args.out, "simplex", 2, degree, solution, symmetry, command
    )
    if output_path is None:
        cg.log_message(f"REJECTED {rule_id}: residual {monomial_err:.2e} ({elapsed:.1f}s)")
        return 1
    with open(output_path, "r", encoding="utf-8") as handle:
        rule = unpack_rule(json.load(handle))
    rule["method"] = (
        "Start of nested triangles in square-root barycentric angle space (rings at distance "
        "(0.75 + 0.96 k) pi / (n + 2) from the boundary, orbits shared out in proportion to the "
        "ring length, equally spaced on each ring), one solve with code/cubature_generic.py "
        "(variable projection, geodesic LM, boundary penalty)"
    )
    rule["reproduce"]["script"] = "code/triangle_ring_start.py"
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
