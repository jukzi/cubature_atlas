"""Move the outermost orbits in, then re-solve a symmetric square rule."""
import argparse
import json
from rule_io import unpack_rule, dumps_rule
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.spatial import cKDTree

import cubature_generic as cg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shift", type=float, required=True, help="Increase in normalized boundary clearance")
    parser.add_argument("--degree", type=int, help="Also verify the next odd degree for a centrally symmetric rule")
    parser.add_argument("--fix-outer-face", action="store_true")
    args = parser.parse_args()
    if not 0 < args.shift < 0.01:
        parser.error("--shift must be between 0 and 0.01")

    rule = unpack_rule(json.loads(args.source.read_text()))
    if rule["domain"] != "square" or rule["quality"] != "PI":
        parser.error("expected a PI square rule")
    nodes, weights = np.array(rule["nodes"]), np.array(rule["weights"])
    degree = rule["degree"]
    if args.degree is not None:
        if (degree % 2 or args.degree != degree + 1
                or rule["symmetry"] not in {"central", "chiral", "demi", "full"}):
            parser.error("--degree requires the next odd degree of a centrally symmetric square rule")
        degree = args.degree
    group, basis = cg.prepare_symmetry(cg.CubeBasis(2, degree), rule["symmetry"])
    orbits = cg.cluster_points_into_orbits(nodes, group, tol=1e-8)
    if sum(orbit.size for orbit in orbits) != len(nodes):
        raise ValueError("input symmetry or node count could not be recovered")
    if not np.isfinite(nodes).all() or not np.isfinite(weights).all() or np.min(weights) <= 0:
        raise ValueError("expected finite nodes and positive weights")
    tree = cKDTree(nodes)
    original_margin = 1 - np.abs(nodes).max()
    target_margin = original_margin + args.shift
    max_radius = 1 - target_margin
    moved = 0
    for orbit in orbits:
        point = orbit.representative_point()
        _, index = tree.query(point)
        orbit.weight_sqrt = np.sqrt(weights[index] / 4)
        radius = np.abs(point).max()
        if radius > max_radius:
            inward = point * (max_radius / radius)
            if args.fix_outer_face:
                active = np.isclose(np.abs(point), radius, rtol=0.0, atol=1e-10)
                directions = orbit.subspace_basis
                orbit.subspace_basis = directions @ null_space(directions[active, :])
                orbit.subspace_origin = inward
                orbit.subspace_coords = np.zeros(orbit.subspace_basis.shape[1])
            else:
                orbit.subspace_coords = orbit.subspace_basis.T @ (inward - orbit.subspace_origin)
            moved += 1

    initial = cg.pack_orbit_parameters(orbits)
    print(f"Moved {moved} orbits to margin {target_margin:.9g} from {original_margin:.9g}")
    for penalty in (1.0, 10.0, 100.0):
        residual, margin, _, params = cg.solve_geodesic_levenberg_marquardt(
            basis, orbits, initial, initial_damping=1e-5, max_steps=140,
            geodesic_threshold=0.0, penalty_margin=target_margin,
            penalty_weight=penalty, require_interior=True,
        )
        if residual < 1e-9:
            residual, params = cg.polish_minimum_norm_gauss_newton(
                basis, orbits, params, max_steps=5, require_interior=True,
            )
        reps, _, _, _ = cg.decode_orbit_representatives(orbits, params)
        margin = basis.base_basis.boundary_distance(reps)
        print(f"Penalty {penalty:g}: residual {residual:.3g}, margin {margin:.9g}")
        if residual < 1e-12 and margin > original_margin:
            break
    else:
        raise SystemExit("No moment solution with a larger boundary margin")

    solution = cg._build_solution_if_positive(basis, orbits, params, residual, margin, "PI")
    if solution is None or len(solution.weights) != len(weights):
        raise SystemExit("Invalid expanded rule")
    scaled_weights = solution.weights * 4
    monomial_error = cg.compute_monomial_residual("cube", 2, degree, solution.nodes, scaled_weights)
    if not monomial_error <= cg.RES_TOL or not (1 - np.abs(solution.nodes).max() > original_margin):
        raise SystemExit("Expanded rule failed moment or boundary check")
    rule.update(
        id=f"CA-C2-{degree:02d}-{len(weights)}-PI-MPC",
        degree=degree,
        nodes=solution.nodes.tolist(),
        weights=scaled_weights.tolist(),
        residual_reported=monomial_error,
        status="numerical",
    )
    rule["method"] += " Outermost orbits moved inward followed by symmetric moment re-solve."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(dumps_rule(rule).rstrip("\n") + "\n")
    print(f"Saved {args.output}. Normalized monomial residual {monomial_error:.3g}.")


if __name__ == "__main__":
    main()
