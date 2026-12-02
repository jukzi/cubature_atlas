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

Usage:
    python code/triangle_row_tensor_start.py --degree 79 --extra 3 --out rules/minimal_pointcount_for_degree_n_PI/triangle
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


def build_start(degree, extra, max_spacing=0.96):
    """Return (Z, N, spacing, centroid, removed, sphere representatives)."""
    z = cg.counting_value("simplex", 2, degree)
    target = z + extra
    if target % 3 == 2:
        target = target + 1
    orbits_needed = target // 3
    centroid = target % 3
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
    args = parser.parse_args()

    degree = args.degree
    z, target, spacing, centroid, removed, reps = build_start(degree, args.extra)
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
    command = "python code/triangle_row_tensor_start.py " + shlex.join(
        ["--degree", str(degree), "--extra", str(args.extra)]
    )
    output_path, rule_id, monomial_err = cg.save_atlas_rule_json(
        args.out, "simplex", 2, degree, solution, "chiral", command
    )
    if output_path is None:
        cg.log_message(f"REJECTED {rule_id}: residual {monomial_err:.2e} ({elapsed:.1f}s)")
        return 1
    with open(output_path, "r", encoding="utf-8") as handle:
        record = json.load(handle)
    record["method"] = (
        "Row-tensor start in square-root barycentric angle space (rows parallel to the edges at "
        "(0.75 + c k) pi / (n + 2), tensor grid per vertex kite), one C3 solve with "
        "code/cubature_generic.py (variable projection, geodesic LM, boundary penalty)"
    )
    record["reproduce"]["script"] = "code/triangle_row_tensor_start.py"
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    cg.log_message(
        f"{solution.quality} {rule_id} residual {monomial_err:.2e} "
        f"bdist {solution.boundary_distance:.2e} -> {output_path} ({elapsed:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
