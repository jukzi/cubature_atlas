#!/usr/bin/env python3
"""C3 triangle rules from a coarse tensor grid plus a dual grid in a disc around the centroid.

Variant of code/triangle_row_tensor_start.py. With s_i = sqrt(lambda_i) the triangle is the
positive octant of the unit sphere (uniform equilibrium measure). In each of the three vertex kites
(vertex i where s_i is the largest coordinate) the base grid is the tensor grid
(D_j, D_k) in A x A with D = arcsin(s), A = {(a + c k) h}, h = pi / (n + 2).

The base spacing c is fixed (--spacing, larger than the 0.96 that gives about Z nodes), so the base
grid has fewer nodes than the target N = Z + extra. The missing nodes are taken from the dual grid,
the cell centres (D_j + c h / 2, D_k + c h / 2) of the same tensor grids: the dual points nearest to
the centroid (geodesic distance on the sphere), whole C3 orbits at a time, so they fill a disc around
the centroid whose radius follows from the number of missing nodes. If the base grid already has
enough nodes, the spacing is raised in steps of 0.01 until it has fewer. The centroid is added if
N = 1 mod 3 (and is then not counted as a dual point). With --dual-region edges the dual points are
taken nearest to the edge midpoints instead (dual band along the edges, for comparison).

One deterministic solve with code/cubature_generic.py (symmetry chiral = C3), no ladder, no random
numbers.

Usage:
    python code/triangle_tensor_dual_start.py --degree 53 --out rules/minimal_pointcount_for_degree_n_PI/triangle
    python code/triangle_tensor_dual_start.py --degree 53 --start-out start53.json --no-solve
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

CENTRE = np.ones(3) / math.sqrt(3.0)


def kite_grid(degree, spacing, first_row, offset):
    """One sphere point per C3 orbit: grid (D1, D2) = (a + c (k + offset)) h in the kite of vertex 3."""
    h = math.pi / (degree + 2)
    rows = first_row * h + spacing * h * (np.arange(0, degree + 5) + offset)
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
    return np.array(points).reshape(-1, 3)


def is_centroid(point):
    return float(np.max(np.abs(point - CENTRE))) < 1e-12


def c3_distance(points, anchor):
    """Geodesic distance from each point to the nearest C3 image of anchor."""
    images = np.array([anchor, np.roll(anchor, 1), np.roll(anchor, 2)])
    return np.arccos(np.clip(points @ images.T, -1.0, 1.0)).min(axis=1)


def build_start(degree, extra=0, spacing=1.0, first_row=0.75, region="centre"):
    """Return (Z, N, spacing, centroid flag, base orbits, dual orbits, disc radius / h, sphere reps)."""
    z = cg.counting_value("simplex", 2, degree)
    target = z + extra
    if target % 3 == 2:
        target = target + 1
    centroid = target % 3
    orbits_needed = target // 3
    h = math.pi / (degree + 2)
    while True:
        base = kite_grid(degree, spacing, first_row, 0.0)
        base = np.array([p for p in base if not is_centroid(p)]).reshape(-1, 3)
        if len(base) <= orbits_needed:
            break
        spacing = round(spacing + 0.01, 10)
    missing = orbits_needed - len(base)
    dual = kite_grid(degree, spacing, first_row, 0.5)
    dual = np.array([p for p in dual if not is_centroid(p)]).reshape(-1, 3)
    if missing > len(dual):
        raise ValueError(f"dual grid has {len(dual)} orbits, {missing} needed")
    if region == "centre":
        dist = np.arccos(np.clip(dual @ CENTRE, -1.0, 1.0))
    else:
        # midpoint of edge 1 (s1 = 0) and its C3 images
        dist = c3_distance(dual, np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0))
    order = np.argsort(dist, kind="stable")
    chosen = dual[order[:missing]]
    radius = float(dist[order[missing - 1]]) / h if missing > 0 else 0.0
    reps = np.vstack([base, chosen]) if missing > 0 else base
    return z, target, spacing, centroid, len(base), missing, radius, reps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--extra", type=int, default=0, help="target N = Z + extra (rounded up to a C3 count)")
    parser.add_argument("--spacing", type=float, default=1.0, help="base grid spacing c in units of h")
    parser.add_argument("--first-row", type=float, default=0.75, help="first row distance a in units of h")
    parser.add_argument("--dual-region", default="centre", choices=["centre", "edges"],
                        help="dual points nearest to the centroid (disc) or to the edge midpoints")
    parser.add_argument("--out", default=None, help="output JSON file or directory for the rule")
    parser.add_argument("--start-out", default=None, help="write the start (barycentric nodes) and the result here")
    parser.add_argument("--no-solve", action="store_true", help="only build and write the start")
    args = parser.parse_args()

    degree = args.degree
    z, target, spacing, centroid, base_count, dual_count, radius, reps = build_start(
        degree, args.extra, args.spacing, args.first_row, args.dual_region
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
        f"degree {degree} Z={z} N={num_points} spacing={spacing:.3f} base={3 * base_count} "
        f"dual={3 * dual_count} radius/h={radius:.2f} centroid={centroid} M_G={sym_basis.num_basis}"
    )
    if num_points != target:
        cg.log_message(f"orbit count mismatch: {num_points} != {target}")
        return 1
    command_args = ["--degree", str(degree), "--extra", str(args.extra), "--spacing", str(args.spacing),
                    "--first-row", str(args.first_row)]
    if args.dual_region != "centre":
        command_args.extend(["--dual-region", args.dual_region])
    command = "python code/triangle_tensor_dual_start.py " + shlex.join(command_args)
    all_nodes = []
    for lam in bary:
        for shift in range(3):
            image = np.roll(lam, shift)
            all_nodes.append([float(image[1]), float(image[2])])
    if centroid:
        all_nodes.append([1.0 / 3.0, 1.0 / 3.0])
    record = {
        "degree": degree,
        "Z": z,
        "N": num_points,
        "spacing": spacing,
        "base_points": 3 * base_count,
        "dual_points": 3 * dual_count,
        "dual_radius_h": radius,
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
        "Coarse tensor grid per vertex kite (rows at (a + c k) pi / (n + 2) from the edges) plus the dual "
        "grid (cell centres) in a disc around the centroid that fills up to N, in square-root barycentric "
        "angle space; one C3 solve with code/cubature_generic.py (variable projection, geodesic LM, "
        "boundary penalty)"
    )
    rule["reproduce"]["script"] = "code/triangle_tensor_dual_start.py"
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
