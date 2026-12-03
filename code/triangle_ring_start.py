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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--extra", type=int, default=0, help="target N = Z + extra (rounded up to a C3 count)")
    parser.add_argument("--first-row", type=float, default=0.75, help="distance of ring 0 in units of h")
    parser.add_argument("--spacing", type=float, default=0.96, help="ring spacing in units of h")
    parser.add_argument("--out", default=None, help="output JSON file or directory for the rule")
    parser.add_argument("--start-out", default=None, help="write the start (barycentric nodes) and the result here")
    parser.add_argument("--no-solve", action="store_true", help="only build and write the start")
    args = parser.parse_args()

    degree = args.degree
    z, target, centroid, dists, counts, reps = build_start(degree, args.extra, args.first_row, args.spacing)
    bary = reps * reps
    points = [row[1:] for row in bary]
    if centroid:
        points.append(np.array([1.0 / 3.0, 1.0 / 3.0]))
    base_basis = cg.SimplexBasis(2, degree)
    group_transforms, sym_basis = cg.prepare_symmetry(base_basis, "chiral")
    orbits = cg._initialize_simplex_orbits_from_points(points, group_transforms)
    num_points = sum(orb.size for orb in orbits)
    ring_text = " ".join(str(3 * int(m)) for m in counts)
    cg.log_message(
        f"degree {degree} Z={z} N={num_points} rings={len(dists)} points per ring: {ring_text}"
        f" centroid={centroid} M_G={sym_basis.num_basis}"
    )
    command = "python code/triangle_ring_start.py " + shlex.join(
        ["--degree", str(degree), "--extra", str(args.extra), "--first-row", str(args.first_row),
         "--spacing", str(args.spacing)]
    )
    record = {
        "degree": degree,
        "Z": z,
        "N": num_points,
        "ring_distances_h": [d / (math.pi / (degree + 2)) for d in dists],
        "points_per_ring": [3 * int(m) for m in counts],
        "centroid": centroid,
        "command": command,
        "start_nodes": start_nodes(bary, centroid),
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
        rule = json.load(handle)
    rule["method"] = (
        "Start of nested triangles in square-root barycentric angle space (rings at distance "
        "(0.75 + 0.96 k) pi / (n + 2) from the boundary, orbits shared out in proportion to the "
        "ring length, equally spaced on each ring), one C3 solve with code/cubature_generic.py "
        "(variable projection, geodesic LM, boundary penalty)"
    )
    rule["reproduce"]["script"] = "code/triangle_ring_start.py"
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(rule, handle, indent=2)
        handle.write("\n")
    cg.log_message(
        f"{solution.quality} {rule_id} residual {monomial_err:.2e} "
        f"bdist {solution.boundary_distance:.2e} -> {output_path} ({elapsed:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
