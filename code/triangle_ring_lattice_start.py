#!/usr/bin/env python3
"""C3 triangle rules at N = Z from outer rings and an inner hexagonal lattice in angle space.

Variant of code/triangle_ring_start.py. With s_i = sqrt(lambda_i) the triangle is the positive
octant of the unit sphere, where the equilibrium measure is uniform. Near the edges the nodes of
the atlas rules lie on nested triangles ("rings") min_i arcsin(s_i) = (a + c k) h, h = pi / (n + 2).
Towards the centroid the rings dissolve: the number of nodes per ring scatters by 10-25 % around the
ring model and the phase along a ring is free. So this start keeps only the outer rings and fills
the inside with a C3 symmetric hexagonal lattice.

Start:
- rings at d_k = (a + c k) h as in code/triangle_ring_start.py, kept while d_k <= f * d_centroid
  (d_centroid = asin(1 / sqrt 3), the distance of the centroid to the edges, f = --inner-fraction);
- the inner region is min_i arcsin(s_i) >= d_cut = d_last + c h / 2 (half way to the next ring);
- the lattice lives in the tangent plane at the centroid (azimuthal equidistant map, geodesic
  distances to the centroid are kept). One lattice vector is parallel to the edges' direction
  (rows parallel to the edges, as the rings). Its spacing g follows from the density of N = Z
  nodes on the octant (area pi / 2): sqrt(3) / 2 g^2 = (pi / 2) / N. If N = 1 mod 3 the lattice
  goes through the centroid, otherwise the centroid is the centre of a lattice triangle;
  both lattices are invariant under the rotation by 120 degrees about the centroid;
- all lattice points in the inner region are nodes; the remaining orbits go to the outer rings in
  proportion to the ring length (largest remainder), equally spaced on each ring.
One deterministic solve with code/cubature_generic.py (symmetry chiral = C3), no ladder, no random
numbers.

Usage:
    python code/triangle_ring_lattice_start.py --degree 53 --out rules/minimal_pointcount_for_degree_n_PI/triangle
    python code/triangle_ring_lattice_start.py --degree 53 --start-out start53.json --no-solve
"""
import argparse
import json
from rule_io import unpack_rule, dumps_rule
import math
import os
import shlex
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubature_generic as cg
import triangle_ring_start as trs

CENTRE = np.ones(3) / math.sqrt(3.0)
# tangent plane at the centroid: U points to vertex 1 (away from edge 1), V along edge 1
AXIS_U = np.array([2.0, -1.0, -1.0]) / math.sqrt(6.0)
AXIS_V = np.array([0.0, 1.0, -1.0]) / math.sqrt(2.0)


def tangent_to_sphere(x, y):
    """Azimuthal equidistant map: tangent point (x, y) at the centroid -> unit vector s."""
    r = math.hypot(x, y)
    if r < 1e-15:
        return CENTRE.copy()
    direction = (x * AXIS_U + y * AXIS_V) / r
    return math.cos(r) * CENTRE + math.sin(r) * direction


def lattice_points(spacing, centred, cut, rows="parallel"):
    """Sphere points of the hexagonal lattice with min_i arcsin(s_i) >= cut.

    Lattice vectors g (0, 1) and g (sqrt 3 / 2, 1 / 2) in the (U, V) plane: the first is parallel to
    edge 1, so rows run parallel to the edges; rows "perpendicular" turns the lattice by 30 degrees
    (b1 along U, rows perpendicular to the edges). centred: the centroid is a lattice point; otherwise
    the lattice is shifted by (b1 + b2) / 3, the centre of a lattice triangle."""
    if rows == "parallel":
        b1 = np.array([0.0, spacing])
        b2 = np.array([math.sqrt(3.0) / 2.0 * spacing, 0.5 * spacing])
    else:
        b1 = np.array([spacing, 0.0])
        b2 = np.array([0.5 * spacing, math.sqrt(3.0) / 2.0 * spacing])
    shift = np.zeros(2) if centred else (b1 + b2) / 3.0
    reach = int(math.ceil(1.2 / spacing)) + 2
    pts = []
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            p = i * b1 + j * b2 + shift
            if math.hypot(p[0], p[1]) > 1.2:
                continue
            s = tangent_to_sphere(p[0], p[1])
            if np.min(s) <= 0.0:
                continue
            if math.asin(min(1.0, float(np.min(s)))) >= cut:
                pts.append(s)
    return pts


def build_start(degree, extra=0, first_row=0.75, ring_spacing=0.96, inner_fraction=0.6, rows="parallel",
                ring_counts="length"):
    """Return (Z, N, centroid, kept ring distances, orbits per ring, lattice size, spacing g / h,
    sphere points: one representative per ring orbit, then all lattice points)."""
    z = cg.counting_value("simplex", 2, degree)
    target = z + extra
    if target % 3 == 2:
        target = target + 1
    centroid = target % 3
    h = math.pi / (degree + 2)
    dists = [d for d in trs.ring_distances(degree, first_row, ring_spacing)
             if d <= inner_fraction * trs.CENTROID_DISTANCE]
    if not dists:
        dists = trs.ring_distances(degree, first_row, ring_spacing)[:1]
    cut = dists[-1] + 0.5 * ring_spacing * h
    spacing = math.sqrt(math.pi / (math.sqrt(3.0) * target))
    inner = lattice_points(spacing, centroid == 1, cut, rows)
    ring_orbits = (target - len(inner)) // 3
    if ring_orbits < len(dists):
        raise ValueError(f"lattice holds {len(inner)} points, too many for N = {target}")
    lengths = [trs.ring_side_length(d) for d in dists]
    counts = trs.apportion(ring_orbits, lengths)
    if ring_counts == "six":
        # outermost ring as in the length model, then 2 orbits (6 points) fewer on each ring inward;
        # the lattice takes the rest: its spacing is the one closest to the density value whose
        # lattice holds exactly the remaining points (search over spacing factors 0.80 ... 1.25)
        counts = np.array([int(counts[0]) - 2 * k for k in range(len(dists))], dtype=int)
        if counts.min() < 1:
            raise ValueError(f"constant step 6 leaves a ring without points: {3 * counts}")
        want = target - 3 * int(counts.sum())
        base = spacing
        best = None
        for step in range(0, 46):
            for sign in (1, -1):
                factor = 1.0 + sign * 0.01 * step
                if factor < 0.8 or factor > 1.25:
                    continue
                trial = lattice_points(base * factor, centroid == 1, cut, rows)
                if best is None or abs(len(trial) - want) < abs(len(best[1]) - want):
                    best = (base * factor, trial)
                if len(trial) == want:
                    break
            if len(best[1]) == want:
                break
        spacing, inner = best
        # what the lattice cannot take goes to the innermost ring
        counts[-1] = counts[-1] + (want - len(inner)) // 3
        if counts[-1] < 1:
            raise ValueError("innermost ring left without points")
    reps = []
    for d, m in zip(dists, counts):
        reps.extend(trs.ring_points(d, int(m)))
    return z, target, centroid, dists, counts, len(inner), spacing / h, np.array(reps), np.array(inner)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--extra", type=int, default=0, help="target N = Z + extra (rounded up to a C3 count)")
    parser.add_argument("--first-row", type=float, default=0.75, help="distance of ring 0 in units of h")
    parser.add_argument("--spacing", type=float, default=0.96, help="ring spacing in units of h")
    parser.add_argument("--inner-fraction", type=float, default=0.6,
                        help="keep rings up to this fraction of the centroid distance; lattice inside")
    parser.add_argument("--ring-counts", default="length", choices=["length", "six"],
                        help="points per ring: in proportion to the ring length, or 6 fewer on each ring inward")
    parser.add_argument("--rows", default="parallel", choices=["parallel", "perpendicular"],
                        help="lattice rows parallel or perpendicular to the edges")
    parser.add_argument("--out", default=None, help="output JSON file or directory for the rule")
    parser.add_argument("--start-out", default=None, help="write the start (barycentric nodes) and the result here")
    parser.add_argument("--no-solve", action="store_true", help="only build and write the start")
    args = parser.parse_args()

    degree = args.degree
    z, target, centroid, dists, counts, inner_count, g_h, reps, inner = build_start(
        degree, args.extra, args.first_row, args.spacing, args.inner_fraction, args.rows, args.ring_counts
    )
    base_basis = cg.SimplexBasis(2, degree)
    group_transforms, sym_basis = cg.prepare_symmetry(base_basis, "chiral")
    # one representative per lattice orbit: the orbits of the C3 action on the lattice points
    points = [row[1:] for row in reps * reps]
    lattice_bary = inner * inner
    taken = np.zeros(len(lattice_bary), dtype=bool)
    for idx, lam in enumerate(lattice_bary):
        if taken[idx]:
            continue
        taken[idx] = True
        if np.max(np.abs(lam - 1.0 / 3.0)) < 1e-12:
            points.append(np.array([1.0 / 3.0, 1.0 / 3.0]))
            continue
        points.append(lam[1:])
        for shift in (1, 2):
            image = np.roll(lam, shift)
            dist = np.max(np.abs(lattice_bary - image), axis=1)
            taken[int(np.argmin(dist))] = True
    orbits = cg._initialize_simplex_orbits_from_points(points, group_transforms)
    num_points = sum(orb.size for orb in orbits)
    ring_text = " ".join(str(3 * int(m)) for m in counts)
    cg.log_message(
        f"degree {degree} Z={z} N={num_points} rings={len(dists)} points per ring: {ring_text}"
        f" lattice={inner_count} g/h={g_h:.3f} centroid={centroid} M_G={sym_basis.num_basis}"
    )
    if num_points != target:
        cg.log_message(f"orbit count mismatch: {num_points} != {target}")
        return 1
    command = "python code/triangle_ring_lattice_start.py " + shlex.join(
        ["--degree", str(degree), "--extra", str(args.extra),
         "--first-row", str(args.first_row), "--spacing", str(args.spacing),
         "--inner-fraction", str(args.inner_fraction)]
        + (["--rows", args.rows] if args.rows != "parallel" else [])
        + (["--ring-counts", args.ring_counts] if args.ring_counts != "length" else [])
    )
    all_nodes = []
    for lam in reps * reps:
        for shift in range(3):
            image = np.roll(lam, shift)
            all_nodes.append([float(image[1]), float(image[2])])
    for lam in lattice_bary:
        all_nodes.append([float(lam[1]), float(lam[2])])
    record = {
        "degree": degree,
        "Z": z,
        "N": num_points,
        "ring_distances_h": [d / (math.pi / (degree + 2)) for d in dists],
        "points_per_ring": ring_text.split(),
        "lattice_points": inner_count,
        "lattice_spacing_h": g_h,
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
        args.out, "simplex", 2, degree, solution, "chiral", command
    )
    if output_path is None:
        cg.log_message(f"REJECTED {rule_id}: residual {monomial_err:.2e} ({elapsed:.1f}s)")
        return 1
    with open(output_path, "r", encoding="utf-8") as handle:
        rule = unpack_rule(json.load(handle))
    rule["method"] = (
        "Start of nested triangles (rings at distance (0.75 + 0.96 k) pi / (n + 2) from the boundary) "
        "outside and a C3 symmetric hexagonal lattice inside, in square-root barycentric angle space; "
        "one solve with code/cubature_generic.py (variable projection, geodesic LM, boundary penalty)"
    )
    rule["reproduce"]["script"] = "code/triangle_ring_lattice_start.py"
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
