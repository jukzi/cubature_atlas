"""Move the nearest triangle orbits inward and restore the full moment equations."""
import argparse
import json
from rule_io import unpack_rule, dumps_rule
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import cubature_generic as solver


def pull_inside(source, destination):
    rule = unpack_rule(json.loads(source.read_text()))
    symmetry = rule.get("symmetry")
    if rule.get("domain") != "triangle" or symmetry not in ("full", "chiral") or rule.get("quality") != "PI":
        raise ValueError("expected a PI triangle rule with symmetry full (S3) or chiral (C3)")
    nodes = np.asarray(rule["nodes"])
    weights = np.asarray(rule["weights"])
    degree = rule["degree"]
    base = solver.SimplexBasis(2, degree)
    group, basis = solver.prepare_symmetry(base, symmetry)
    orbits = solver.cluster_points_into_orbits(nodes, group, tol=1e-9)
    if sum(orbit.size for orbit in orbits) != len(weights):
        raise ValueError("could not reconstruct the rule's triangle orbits")
    tree = cKDTree(nodes)
    for orbit in orbits:
        distance, index = tree.query(orbit.initial_point)
        if distance >= 1e-12:
            raise ValueError("could not match an orbit representative to the input rule")
        orbit.weight_sqrt = math.sqrt(2 * weights[index])
    initial = solver.pack_orbit_parameters(orbits)
    initial_margin = base.boundary_distance(nodes)
    if np.linalg.norm(solver.evaluate_moment_residual(basis, orbits, initial)) >= 1e-12:
        raise ValueError("input exceeds the symmetry-reduced moment tolerance")
    best_margin = initial_margin
    for factor in (2, 1.5, 1.25):
        target = factor * initial_margin
        print(f"initial margin={initial_margin:.8g}, target={target:.8g}", flush=True)
        residual, margin, _, pulled = solver.solve_geodesic_levenberg_marquardt(
            basis, orbits, initial.copy(), max_steps=140, stagnation_window=25,
            initial_damping=1e-2, geodesic_threshold=0, penalty_margin=target,
            penalty_weight=1.0, require_interior=True, phase_label="pull", verbose=False,
        )
        print(f"pull residual={residual:.3e}, margin={margin:.8g}", flush=True)
        residual, margin, _, polished = solver.solve_geodesic_levenberg_marquardt(
            basis, orbits, pulled, max_steps=150, stagnation_window=25,
            initial_damping=1e-3, geodesic_threshold=0, penalty_margin=None,
            penalty_weight=0, require_interior=True, phase_label="polish", verbose=False,
        )
        residual, polished = solver.polish_minimum_norm_gauss_newton(
            basis, orbits, polished, max_steps=10, require_interior=True,
        )
        representatives = solver.decode_orbit_representatives(orbits, polished)[0]
        margin = base.boundary_distance(representatives)
        print(f"polished residual={residual:.3e}, margin={margin:.8g}", flush=True)
        if residual >= 1e-12 or margin <= best_margin * 1.001:
            continue
        solution = solver._build_solution_if_positive(basis, orbits, polished, residual, margin, "PI")
        if solution is None:
            continue
        new_nodes, new_weights = solution.nodes, 0.5 * solution.weights
        reported = solver.compute_monomial_residual("simplex", 2, degree, new_nodes, new_weights)
        if reported > 1e-11:
            continue
        best_margin = margin
        rule["nodes"] = new_nodes.tolist()
        rule["weights"] = new_weights.tolist()
        rule["residual_reported"] = reported
        rule["status"] = "numerical"
        rule["method"] += " The nearest orbits were moved inward before the moments were restored."
        destination.write_text(dumps_rule(rule).rstrip("\n") + "\n")
        if margin > 1.05 * initial_margin:
            break
    if best_margin == initial_margin:
        raise ValueError("no inward move survived polishing")
    print(f"saved {destination}, margin {initial_margin:.8g} -> {best_margin:.8g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pull_inside(args.source, args.destination)


if __name__ == "__main__":
    main()
