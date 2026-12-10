#!/usr/bin/env python3
"""C3 triangle rules from a row-tensor start in square-root barycentric angle space.

Observation (PI triangle rules of odd degree n in the atlas): with s_i = sqrt(lambda_i)
the triangle becomes the positive octant of the unit sphere, where the equilibrium
measure Dirichlet(1/2, 1/2, 1/2) is uniform. In the distance to an edge,
D_i = arcsin(s_i), the nodes lie in rows parallel to every edge at about
(0.75 + 0.96 k) h with h = pi / (n + 2), like Gauss-Legendre nodes in the half angle.
Near a vertex the rows of the two adjacent edges cross: locally a tensor grid.

Start: split the octant into three kites, one per vertex (vertex i where s_i is the
largest coordinate). In each kite put the tensor grid (D_j, D_k) in A x A with
A = {(0.75 + c k) h}. The spacing c is lowered from 0.96 in steps of 0.001 until the
grid has enough C3 orbits for the target N; surplus orbits are removed at the
vertices (largest s_i); the centroid is added if N = 1 mod 3. One deterministic solve
with code/cubature_generic.py (symmetry chiral = C3, stage V + A + B), no ladder, no
random numbers.

The target is N = Z + extra, rounded up to a count C3 can reach (N mod 3 in {0, 1}).

Seam at the edge midpoints (--seam-free): on every edge the rows of the two vertex
kites meet in the middle. They join without a seam only for c = (n - 1) / (2 j)
(one point in the middle, or a gap of exactly c). For odd n the seam-free grid with
c near 0.955 has about Z + 2 nodes, so c = 0.96 works. For even n, Z + 2 falls
between two seam-free grids (c near 0.966 lacks 2 to 12 orbits, c near 0.945 has 7 to
21 too many), and c = 0.96 leaves a gap of about half a spacing in the middle of each
edge. With --seam-free the seam-free c nearest to 0.96 is used; missing orbits are
added one by one at the kite point farthest from all nodes (they land on the kite
borders), surplus orbits are removed at the vertices.

Usage:
    python code/triangle_row_tensor_start.py --degree 79 --extra 3 --out rules/minimal_pointcount_for_degree_n_PI/triangle
    python code/triangle_row_tensor_start.py --degree 90 --extra 2 --seam-free --out rules/minimal_pointcount_for_degree_n_PI/triangle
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


def kite_representatives(degree, spacing, first_row=0.75):
    """Return one sphere point (s1, s2, s3) per C3 orbit: tensor grid in the kite of vertex 3."""
    h = math.pi / (degree + 2)
    rows = first_row * h + spacing * h * np.arange(0, degree + 5)
    rows = rows[rows < math.pi / 4 + 1e-9]
    points = []
    for p in rows:
        for q in rows:
            s1 = math.sin(p)
            s2 = math.sin(q)
            rest = 1.0 - s1 * s1 - s2 * s2
            if rest <= 0.0:
                continue
            s3 = math.sqrt(rest)
            if s3 >= max(s1, s2) - 1e-12:
                points.append((s1, s2, s3))
    return np.array(points)


def seam_free_spacing(degree, gaps):
    """Spacing c that makes the first edge row uniform: (n - 1) / 2 = c * gaps.

    On an edge D_j + D_k = (n + 2) / 2 in units of h. The two vertex kites put the
    first and the last point of the edge row at 0.75 h from the vertices, so the row
    spans (n - 1) / 2. With this c the two grids meet in the middle of the edge
    either in one point or with a gap of exactly c; any other c leaves a seam
    (a gap between 0 and c, or between c and 2c) in the middle of every edge.
    """
    return (degree - 1) / (2.0 * gaps)


def c3_images(reps):
    """Return all C3 images (cyclic shifts) of the sphere points reps."""
    return np.concatenate([reps, np.roll(reps, 1, axis=1), np.roll(reps, 2, axis=1)])


def farthest_orbits(degree, reps, centroid, count, first_row=0.75):
    """Add count C3 orbits greedily at the kite point farthest from all nodes.

    Candidates: a fine grid in the kite of vertex 3 (angles D1, D2 in steps of h / 20)
    at least first_row * h from every edge. Distance: geodesic angle on the sphere
    to every node and its C3 images, plus the centroid if it is a node.
    """
    h = math.pi / (degree + 2)
    grid = np.arange(first_row * h, math.pi / 4 + 1e-9, h / 20.0)
    cand = []
    for p in grid:
        for q in grid:
            s1 = math.sin(p)
            s2 = math.sin(q)
            rest = 1.0 - s1 * s1 - s2 * s2
            if rest <= 0.0:
                continue
            s3 = math.sqrt(rest)
            if s3 >= max(s1, s2) - 1e-12 and math.asin(min(s3, 1.0)) >= first_row * h:
                cand.append((s1, s2, s3))
    cand = np.array(cand)
    nodes = c3_images(reps)
    if centroid:
        nodes = np.vstack([nodes, np.full((1, 3), math.sqrt(1.0 / 3.0))])
    dist = np.arccos(np.clip(cand @ nodes.T, -1.0, 1.0)).min(axis=1)
    added = []
    for _ in range(count):
        best = int(np.argmax(dist))
        point = cand[best]
        added.append(point)
        images = c3_images(point[None, :])
        dist = np.minimum(dist, np.arccos(np.clip(cand @ images.T, -1.0, 1.0)).min(axis=1))
    if not added:
        return reps
    return np.vstack([reps, np.array(added)])


def build_start(degree, extra, max_spacing=0.96, seam_free=False):
    """Return (Z, N, spacing, centroid, removed, sphere representatives).

    removed < 0 means that -removed orbits were added by farthest-point filling.
    """
    z = cg.counting_value("simplex", 2, degree)
    target = z + extra
    if target % 3 == 2:
        target = target + 1
    orbits_needed = target // 3
    centroid = target % 3
    if seam_free:
        # the seam-free spacing (n - 1) / (2 j) nearest to max_spacing; missing orbits
        # are filled at the farthest kite points, surplus orbits removed at the vertices
        gaps = int(round((degree - 1) / (2.0 * max_spacing)))
        spacing = seam_free_spacing(degree, gaps)
        reps = kite_representatives(degree, spacing)
        if len(reps) < orbits_needed:
            missing = orbits_needed - len(reps)
            reps = farthest_orbits(degree, reps, centroid, missing)
            return z, target, spacing, centroid, -missing, reps
    else:
        spacing = max_spacing
        reps = kite_representatives(degree, spacing)
        step = 0
        while len(reps) < orbits_needed:
            step = step + 1
            spacing = max_spacing - 0.001 * step
            reps = kite_representatives(degree, spacing)
    removed = len(reps) - orbits_needed
    order = np.argsort(-reps[:, 2], kind="stable")
    keep = np.sort(order[removed:])
    return z, target, spacing, centroid, removed, reps[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--extra", type=int, default=3, help="target N = Z + extra (rounded up to a C3 count)")
    parser.add_argument("--out", default=None, help="output JSON file or directory")
    parser.add_argument(
        "--seam-free",
        action="store_true",
        help="spacing (n - 1) / (2 j) nearest to --max-spacing, missing orbits at the farthest kite points",
    )
    parser.add_argument("--max-spacing", type=float, default=0.96, help="largest row spacing c in units of h")
    args = parser.parse_args()

    degree = args.degree
    z, target, spacing, centroid, removed, reps = build_start(
        degree, args.extra, max_spacing=args.max_spacing, seam_free=args.seam_free
    )
    bary = reps * reps
    points = [row[1:] for row in bary]
    if centroid:
        points.append(np.array([1.0 / 3.0, 1.0 / 3.0]))
    base_basis = cg.SimplexBasis(2, degree)
    group_transforms, sym_basis = cg.prepare_symmetry(base_basis, "chiral")
    orbits = cg._initialize_simplex_orbits_from_points(points, group_transforms)
    num_points = sum(orb.size for orb in orbits)
    cg.log_message(
        f"degree {degree} Z={z} N={num_points} spacing={spacing:.3f} removed={removed} "
        f"centroid={centroid} M_G={sym_basis.num_basis}"
    )
    started = time.time()
    solution = cg.solve_from_single_start(sym_basis, orbits)
    elapsed = time.time() - started
    if solution is None:
        cg.log_message(f"no rule ({elapsed:.1f}s)")
        return 1
    command_args = ["--degree", str(degree), "--extra", str(args.extra)]
    if args.seam_free:
        command_args.append("--seam-free")
    if args.max_spacing != 0.96:
        command_args.extend(["--max-spacing", str(args.max_spacing)])
    command = "python code/triangle_row_tensor_start.py " + shlex.join(command_args)
    output_path, rule_id, monomial_err = cg.save_atlas_rule_json(
        args.out, "simplex", 2, degree, solution, "chiral", command
    )
    if output_path is None:
        cg.log_message(f"REJECTED {rule_id}: residual {monomial_err:.2e} ({elapsed:.1f}s)")
        return 1
    with open(output_path, "r", encoding="utf-8") as handle:
        record = unpack_rule(json.load(handle))
    record["method"] = (
        "Row-tensor start in square-root barycentric angle space (rows parallel to the edges at "
        "(0.75 + c k) pi / (n + 2), tensor grid per vertex kite), one C3 solve with "
        "code/cubature_generic.py (variable projection, geodesic LM, boundary penalty)"
    )
    record["reproduce"]["script"] = "code/triangle_row_tensor_start.py"
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(dumps_rule(record).rstrip("\n"))
        handle.write("\n")
    cg.log_message(
        f"{solution.quality} {rule_id} residual {monomial_err:.2e} "
        f"bdist {solution.boundary_distance:.2e} -> {output_path} ({elapsed:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
