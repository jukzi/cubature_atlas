"""L2 minimisation of a cube rule using its symmetry-reduced moment equations."""
import argparse
import json
from rule_io import unpack_rule, dumps_rule
import math
from pathlib import Path

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.spatial import cKDTree

import cubature_generic as solver


def minimize(source, destination):
    rule = unpack_rule(json.loads(source.read_text()))
    if rule.get("domain") != "cube" or rule.get("quality") != "PI" or len(rule["nodes"][0]) != 3:
        raise ValueError("expected a three-dimensional cube rule with positive weights and interior nodes")
    nodes = np.asarray(rule["nodes"])
    weights = np.asarray(rule["weights"])
    base = solver.CubeBasis(3, rule["degree"])
    group, basis = solver.prepare_symmetry(base, rule["symmetry"])
    orbits = solver.cluster_points_into_orbits(nodes, group, tol=1e-9)
    tree = cKDTree(nodes)
    for orbit in orbits:
        distance, index = tree.query(orbit.initial_point)
        if distance >= 1e-12:
            raise ValueError("could not match an orbit representative to the input nodes")
        orbit.weight_sqrt = math.sqrt(weights[index] / 8.0)
    initial = solver.pack_orbit_parameters(orbits)
    layout = solver.orbit_layout(orbits)
    columns = layout.weight_columns

    def objective(params):
        return float(layout.sizes @ (params[columns] ** 4))

    def margin(params):
        representatives = solver.decode_orbit_representatives(orbits, params)[0]
        return base.boundary_distance(representatives)

    params = initial.copy()
    initial_objective = objective(params)
    min_margin = max(1e-12, 0.99 * margin(params))
    if np.linalg.norm(solver.evaluate_moment_residual(basis, orbits, params)) >= 1e-12:
        raise ValueError("input rule does not satisfy the symmetry-reduced moment equations")
    accepted = 0
    for _ in range(10):
        _, jacobian, _ = solver.evaluate_residual_and_jacobian(basis, orbits, params)
        q, r = qr(jacobian.T, mode="economic", check_finite=False)
        gradient = np.zeros(len(params))
        gradient[columns] = 4 * layout.sizes * params[columns] ** 3
        # Remove the component in the row space of the moment Jacobian.
        descent = q @ (q.T @ gradient) - gradient
        norm = float(np.linalg.norm(descent))
        if norm < 1e-13:
            break
        objective_before = objective(params)
        improved = False
        for scale in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6):
            trial = params + (scale / norm) * descent
            trial_residual = solver.evaluate_moment_residual(basis, orbits, trial)
            # Correct the trial point back onto the moment equations with chord-Newton steps.
            for _ in range(5):
                if np.linalg.norm(trial_residual) < 1e-14:
                    break
                correction = solve_triangular(r.T, trial_residual, lower=True, check_finite=False)
                trial -= q @ correction
                trial_residual = solver.evaluate_moment_residual(basis, orbits, trial)
            if (np.linalg.norm(trial_residual) < 1e-13 and np.all(trial[columns] > 0)
                    and margin(trial) >= min_margin and objective(trial) < objective_before):
                params = trial
                accepted += 1
                improved = True
                break
        if not improved:
            break

    out_nodes, out_weights = solver.expand_orbits_to_nodes(
        solver.unpack_orbit_parameters(orbits, params), group
    )
    if len(out_nodes) != len(nodes):
        raise ValueError("orbit expansion changed the node count")
    print(f"{rule['id']} accepted={accepted}, sum(w^2) "
          f"{64*initial_objective:.12g} -> {64*objective(params):.12g}, "
          f"margin {margin(initial):.8g} -> {margin(params):.8g}", flush=True)
    if objective(params) >= initial_objective * (1 - 1e-6):
        raise ValueError("no material reduction in the sum of squared weights")

    rule["nodes"] = out_nodes.tolist()
    rule["weights"] = (8 * out_weights).tolist()
    rule["residual_reported"] = solver.compute_monomial_residual(
        "cube", 3, rule["degree"], out_nodes, out_weights * 8.0
    )
    if rule["residual_reported"] >= 1e-11:
        raise ValueError("minimised rule exceeds the atlas moment tolerance")
    rule["status"] = "numerical"
    rule["method"] += ". The weights were L2-minimised in the symmetry-reduced moment equations."
    destination.write_text(dumps_rule(rule).rstrip("\n") + "\n")
    print(f"Wrote {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    minimize(args.source, args.destination)


if __name__ == "__main__":
    main()
