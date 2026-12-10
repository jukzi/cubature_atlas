"""Turn a PO rule into a PI rule: move the outer orbits into the largest gaps inside and re-solve.

A PO rule of the atlas has a few nodes outside the domain. This program keeps
the node count and the symmetry, takes every orbit with a node outside (or on
the boundary) out of the rule and puts it back inside at one place:

  gap        the centre of the largest empty ball inside the domain
             (Euclidean distance to the other nodes and to the boundary);
  angle-gap  the same in angle coordinates (simplex: square roots of the
             barycentric coordinates on the unit sphere, arc length;
             cube: theta_i = arccos(x_i)), so the boundary rows count as
             dense as the middle;
  centre     the largest gap among the points near the centroid (within two
             mean node spacings of it).

The orbits are placed one after the other, largest gap first; a moved orbit
keeps its orbit type (a point on a mirror line stays on its line). The
candidate points are a fixed grid, so everything is deterministic: no random
numbers, no change of the node count. The weight of a moved orbit is the mean
weight of its nearest nodes. Then the single-start pipeline of
code/cubature_generic.py (solve_from_single_start: variable projection,
geodesic LM with boundary penalty, pull inside, minimum-norm Gauss-Newton)
solves the moment equations from this start, the other orbits starting at
their positions in the PO rule.

The start and the result are written to --start-out (JSON with the command),
an accepted rule to --out (atlas format, status numerical).

Example:
    python code/po_relocate_outer.py rules/minimal_pointcount_for_degree_n_PO/triangle/CA-T2-57-571-PO-MPC.json --mode gap --out /tmp/po2pi
"""
import argparse
import json
from rule_io import unpack_rule, dumps_rule
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import cubature_generic as cg

DOMAINS = {
    "triangle": ("simplex", 2),
    "tetra": ("simplex", 3),
    "square": ("cube", 2),
    "cube": ("cube", 3),
}


def candidate_grid(domain, dimension):
    """Regular grid of candidate points covering the domain (strictly inside)."""
    steps = 240 if dimension == 2 else 48
    if domain == "cube":
        axis = -1.0 + (np.arange(steps) + 0.5) * (2.0 / steps)
        mesh = np.meshgrid(*([axis] * dimension), indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)
    axis = (np.arange(steps) + 1.0 / (dimension + 1.0)) / steps
    mesh = np.meshgrid(*([axis] * dimension), indexing="ij")
    points = np.stack([m.ravel() for m in mesh], axis=1)
    return points[np.sum(points, axis=1) < 1.0]


def to_metric(points, domain, metric):
    """Map points to the coordinates in which distances are measured."""
    if metric == "euclid":
        return np.asarray(points, dtype=float)
    if domain == "cube":
        return np.arccos(np.clip(points, -1.0, 1.0))
    bary = np.concatenate([1.0 - np.sum(points, axis=1, keepdims=True), points], axis=1)
    return np.sqrt(np.clip(bary, 0.0, None))


def boundary_gap(points, domain, dimension, metric):
    """Distance of each point to the boundary in the chosen metric."""
    if domain == "cube":
        if metric == "euclid":
            return 1.0 - np.max(np.abs(points), axis=1)
        theta = np.arccos(np.clip(points, -1.0, 1.0))
        return np.min(np.minimum(theta, math.pi - theta), axis=1)
    bary = np.concatenate([1.0 - np.sum(points, axis=1, keepdims=True), points], axis=1)
    if metric == "euclid":
        heights = np.array([1.0 / math.sqrt(dimension)] + [1.0] * dimension)
        return np.min(bary * heights, axis=1)
    return np.min(np.arcsin(np.sqrt(np.clip(bary, 0.0, 1.0))), axis=1)


def point_distance(a, b, domain, metric):
    """Distance between metric coordinates a (k x m) and b (m) or rows of b."""
    if metric == "angle" and domain == "simplex":
        cosine = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
        return np.arccos(cosine)
    return np.linalg.norm(a - b, axis=-1)


def chord_to_metric(chord, domain, metric):
    """Convert a Euclidean distance in metric coordinates into the metric distance."""
    if metric == "angle" and domain == "simplex":
        return 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    return chord


def orbit_images(point, group):
    """Distinct images of a point under the group."""
    images = cg._group_images(np.asarray(point, dtype=float), group)
    keep = cg.unique_row_indices(np.round(images, 9))
    return images[np.sort(keep)]


def place_orbit(orbit, occupied, grid, group, domain, dimension, metric, centre_radius, centroid):
    """Best candidate point for one orbit: largest gap, same orbit size."""
    basis = orbit.subspace_basis
    origin = orbit.subspace_origin
    if basis.shape[1] == 0:
        return origin.copy()
    if basis.shape[1] < dimension:
        candidates = origin + (grid - origin) @ basis @ basis.T
        candidates = candidates[np.unique(np.round(candidates, 9), axis=0, return_index=True)[1]]
    else:
        candidates = grid
    margin = boundary_gap(candidates, domain, dimension, "euclid")
    candidates = candidates[margin > 1e-6]
    if centre_radius is not None:
        near = np.linalg.norm(candidates - centroid, axis=1) <= centre_radius
        candidates = candidates[near]
    linears, translations = cg._stacked_transforms(group)
    order = len(group)
    # images[g, k] = g(candidate k)
    images = np.einsum("gij,kj->gki", linears, candidates) + translations[:, None, :]
    tree = cKDTree(to_metric(occupied, domain, metric))
    score = np.full(len(candidates), np.inf)
    for g in range(order):
        chord, _ = tree.query(to_metric(images[g], domain, metric))
        score = np.minimum(score, chord_to_metric(chord, domain, metric))
        score = np.minimum(score, boundary_gap(images[g], domain, dimension, metric))
    # Distances between the images of one candidate: equal images belong to the
    # stabiliser; the orbit size must stay the same.
    equal_pairs = np.zeros(len(candidates), dtype=int)
    for g in range(order):
        mapped_g = to_metric(images[g], domain, metric)
        for h in range(order):
            if h == g:
                continue
            raw = np.linalg.norm(images[g] - images[h], axis=1)
            equal = raw < 1e-9
            equal_pairs += equal
            dist = point_distance(mapped_g, to_metric(images[h], domain, metric), domain, metric)
            score = np.where(equal, score, np.minimum(score, dist))
    wanted = order * (order // orbit.size - 1)
    score = np.where(equal_pairs == wanted, score, -1.0)
    best = int(np.argmax(score))
    if score[best] <= 0.0:
        return None
    return candidates[best]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rule", type=Path, help="PO rule in atlas format")
    parser.add_argument("--mode", choices=("gap", "angle-gap", "centre"), default="gap")
    parser.add_argument("--symmetry", default=None, help="symmetry of cubature_generic.py (default: from the rule, none if missing)")
    parser.add_argument("--out", default=None, help="output directory or file for an accepted rule")
    parser.add_argument("--start-out", default=None, help="write the start and the result here (JSON)")
    args = parser.parse_args()

    rule = unpack_rule(json.loads(args.rule.read_text()))
    domain, dimension = DOMAINS[rule["domain"]]
    symmetry = args.symmetry or rule.get("symmetry") or "none"
    degree = int(rule["degree"])
    nodes = np.asarray(rule["nodes"], dtype=float)
    weights = np.asarray(rule["weights"], dtype=float)
    volume = float(np.sum(weights))
    if domain == "cube":
        base = cg.CubeBasis(dimension, degree)
    else:
        base = cg.SimplexBasis(dimension, degree)
    group, sym_basis = cg.prepare_symmetry(base, symmetry)
    orbits = cg.cluster_points_into_orbits(nodes, group, tol=1e-9)
    if sum(o.size for o in orbits) != len(weights):
        raise SystemExit(f"rule is not {symmetry} symmetric: orbit sizes do not add up")
    tree = cKDTree(nodes)
    orbit_weight = []
    outer = []
    for idx, orbit in enumerate(orbits):
        _, index = tree.query(orbit.initial_point)
        orbit_weight.append(weights[index] / volume)
        images = orbit_images(orbit.initial_point, group)
        if base.boundary_distance(images) <= 0.0:
            outer.append(idx)
    cg.log_message(f"{args.rule.name}: {len(orbits)} orbits, outer orbits {len(outer)} "
                   f"({sum(orbits[i].size for i in outer)} nodes), symmetry {symmetry}, mode {args.mode}")
    if not outer:
        raise SystemExit("no node outside: nothing to move")

    metric = "angle" if args.mode == "angle-gap" else "euclid"
    grid = candidate_grid(domain, dimension)
    centroid = np.zeros(dimension) if domain == "cube" else np.full(dimension, 1.0 / (dimension + 1))
    inner_nodes = np.concatenate([orbit_images(orbits[i].initial_point, group)
                                  for i in range(len(orbits)) if i not in outer]) if len(outer) < len(orbits) else np.zeros((0, dimension))
    centre_radius = None
    if args.mode == "centre":
        spacing = float(np.mean(cKDTree(inner_nodes).query(inner_nodes, k=2)[0][:, 1]))
        centre_radius = 2.0 * spacing
    occupied = inner_nodes
    moved = []
    for idx in sorted(outer, key=lambda i: orbits[i].size):
        orbit = orbits[idx]
        point = place_orbit(orbit, occupied, grid, group, domain, dimension, metric, centre_radius, centroid)
        if point is None:
            raise SystemExit(f"no candidate place for orbit {idx}")
        images = orbit_images(point, group)
        occupied = np.concatenate([occupied, images])
        near = cKDTree(nodes).query(point, k=min(6, len(nodes)))[1]
        orbit_weight[idx] = float(np.mean(weights[near])) / volume
        coords = orbit.subspace_basis.T @ (point - orbit.subspace_origin)
        orbit.subspace_coords = coords
        orbit.initial_point = point
        moved.append([float(v) for v in point])
        cg.log_message(f"  orbit {idx} (size {orbit.size}) -> {np.round(point, 6).tolist()}")
    for orbit, weight in zip(orbits, orbit_weight):
        orbit.weight_sqrt = math.sqrt(max(weight, 1e-12))

    root = Path(__file__).resolve().parent.parent
    try:
        rule_path = args.rule.resolve().relative_to(root).as_posix()
    except ValueError:
        rule_path = str(args.rule)
    command = "python code/po_relocate_outer.py " + shlex.join(
        [rule_path, "--mode", args.mode] + (["--symmetry", args.symmetry] if args.symmetry else []))
    start_nodes = np.concatenate([orbit_images(o.representative_point(), group) for o in orbits])
    record = {"rule": rule["id"], "mode": args.mode, "symmetry": symmetry, "command": command,
              "moved": moved, "start_nodes": start_nodes.tolist()}
    started = time.time()
    solution = cg.solve_from_single_start(sym_basis, orbits)
    elapsed = time.time() - started
    record["time"] = elapsed
    record["quality"] = None if solution is None else solution.quality
    if solution is not None:
        record["nodes"] = np.asarray(solution.nodes).tolist()
        record["weights"] = (np.asarray(solution.weights) * volume).tolist()
        record["boundary_distance"] = float(solution.boundary_distance)
    if args.start_out:
        Path(args.start_out).write_text(dumps_rule(record) if "weights" in record else json.dumps(record))
    if solution is None:
        cg.log_message(f"no rule ({elapsed:.1f}s)")
        return 1
    if solution.quality != "PI":
        cg.log_message(f"only {solution.quality}, bdist {solution.boundary_distance:.2e} ({elapsed:.1f}s)")
        return 1
    if args.out and not args.out.endswith(".json"):
        Path(args.out).mkdir(parents=True, exist_ok=True)
    output_path, rule_id, monomial_err = cg.save_atlas_rule_json(
        args.out, domain, dimension, degree, solution, symmetry, command)
    if output_path is None:
        cg.log_message(f"REJECTED {rule_id}: residual {monomial_err:.2e} ({elapsed:.1f}s)")
        return 1
    saved = unpack_rule(json.loads(Path(output_path).read_text()))
    saved["method"] = (
        f"Start from the PO rule {rule['id']} with every orbit outside the domain moved into the "
        f"largest gap inside ({args.mode}); one solve with code/cubature_generic.py "
        "(variable projection, geodesic LM, boundary penalty)"
    )
    saved["reproduce"]["script"] = "code/po_relocate_outer.py"
    Path(output_path).write_text(dumps_rule(saved).rstrip("\n") + "\n")
    cg.log_message(f"PI {rule_id} residual {monomial_err:.2e} bdist {solution.boundary_distance:.2e} "
                   f"-> {output_path} ({elapsed:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
