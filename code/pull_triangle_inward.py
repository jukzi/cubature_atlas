"""Move the outer orbits of a symmetric triangle or tetrahedron rule inward and re-solve the moment equations.

Simplex version of code/pull_cube_inward.py (same modes and options): the
reference triangle is x, y >= 0, x + y <= 1 with area 1/2, the reference
tetrahedron x, y, z >= 0, x + y + z <= 1 with volume 1/6. The margin is the
smallest barycentric coordinate of all nodes, "radially" means along the line
through the centroid, and the barrier is the sum of exp(-b_i / tau) over the
d + 1 barycentric coordinates b_i of every node.

Description of the cube version:

A rule with more unknowns than symmetric moment equations lies on a family of
rules. A member whose outermost nodes sit very close to a face (or whose
smallest weights belong to those nodes) can be badly conditioned, so that the
Krawczyk test of tools/verify_rigorous.py fails. This program moves the outer
nodes towards the interior. With --mode move:

1. every orbit whose representative lies outside the cube shrunk to the target
   margin t (max |x_i| > 1 - t) is moved radially to max |x_i| = 1 - t;
2. Levenberg-Marquardt with the exponential boundary penalty of
   code/cubature_generic.py (faces moved inward by t) restores the moment
   equations while it keeps the nodes away from the faces;
3. minimum-norm Gauss-Newton without penalty polishes the residual to the
   rounding level (the smallest change of the unknowns).

The target margin starts at --factor times the margin of the input rule and is
multiplied by --factor after every successful step, until a step fails or
--steps is reached (--mode move).

The default --mode nullspace takes smaller steps along the family itself: the
descent direction of the barrier sum exp((|x_c| - 1) / tau) over all nodes and
coordinates (tau = --tau-factor times |margin|, so the outermost nodes dominate)
is projected onto the null space of the symmetric moment Jacobian, the first
step moves no node by more than --fraction of the margin (halved on failure,
doubled after success up to 8 times --fraction), and minimum-norm Gauss-Newton removes the
second-order error. A step is accepted if the rule stays exact and its margin
grows; nodes inside stay inside. The input may also be a PO rule (nodes
outside): the margin is then negative and the walk moves the outer nodes
towards the faces. Every accepted rule (residual below --tol, all weights
positive, same symmetry and node count; PI if all nodes are inside, else PO)
is written as <out-prefix>-<k>.json; the input is never overwritten. Everything is
deterministic: no random numbers, no change of the node count.

Example:
    python code/pull_triangle_inward.py rule.json --symmetry chiral --out-prefix pulled/rule
"""

import argparse
import json
from rule_io import unpack_rule, dumps_rule
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cubature_generic as cg  # noqa: E402

SYMMETRY_ALIASES = {"sym3": "chiral", "C3": "chiral", "S3": "full", "sym12": "chiral", "A4": "chiral", "T": "chiral", "sym24": "full", "S4": "full", "Td": "full"}
VOLUMES = {"triangle": 0.5, "tetra": 1.0 / 6.0}


def load_orbits(rule, symmetry):
    nodes = np.asarray(rule["nodes"], dtype=float)
    weights = np.asarray(rule["weights"], dtype=float)
    dimension = int(rule["dimension"])
    degree = int(rule["degree"])
    volume = VOLUMES[rule["domain"]]
    base = cg.SimplexBasis(dimension, degree)
    prepared = cg.prepare_symmetry(base, symmetry)
    if prepared is None:
        raise ValueError("symmetry %s does not apply to the %s" % (symmetry, rule["domain"]))
    group, basis = prepared
    orbits = cg.cluster_points_into_orbits(nodes, group, tol=1e-9)
    if sum(orbit.size for orbit in orbits) != len(nodes):
        raise ValueError("the nodes are not a union of complete %s orbits" % symmetry)
    tree = cKDTree(nodes)
    for orbit in orbits:
        distance, index = tree.query(orbit.representative_point())
        if distance >= 1e-9:
            raise ValueError("could not match an orbit representative to the input rule")
        orbit.weight_sqrt = math.sqrt(weights[index] / volume)
    return base, basis, orbits, volume


def centroid(dimension):
    return np.full(dimension, 1.0 / (dimension + 1))


def bary_gradients(dimension):
    """gradients of the d + 1 barycentric coordinates with respect to the cartesian coordinates"""
    return np.vstack([-np.ones(dimension), np.eye(dimension)])


def barycentric(point):
    return np.concatenate([[1.0 - float(np.sum(point))], point])


def move_outer_orbits(orbits, params, margin):
    """Move every orbit with a barycentric coordinate below margin towards the centroid onto it."""
    cg.unpack_orbit_parameters(orbits, params)
    moved = 0
    for orbit in orbits:
        if orbit.spatial_dof == 0:
            continue
        point = orbit.representative_point()
        smallest = float(barycentric(point).min())
        if smallest < margin:
            dimension = len(point)
            middle = 1.0 / (dimension + 1)
            scale = (middle - margin) / (middle - smallest)
            inward = centroid(dimension) + scale * (point - centroid(dimension))
            orbit.subspace_coords = orbit.subspace_basis.T @ (inward - orbit.subspace_origin)
            moved += 1
    return moved, cg.pack_orbit_parameters(orbits)


def pull_step(base, basis, orbits, params, margin, tol, penalty_weights):
    """One target margin: move, penalised LM, polish. Returns (residual, margin, params) or None."""
    moved, start = move_outer_orbits(orbits, params, margin)
    print("target margin %.6g: moved %d orbits" % (margin, moved), flush=True)
    for penalty in penalty_weights:
        residual, _, _, pulled = cg.solve_geodesic_levenberg_marquardt(
            basis, orbits, start.copy(), max_steps=80, stagnation_window=20,
            initial_damping=1e-4, geodesic_threshold=0.0, penalty_margin=margin,
            penalty_weight=penalty, require_interior=True, phase_label="pull",
        )
        residual, _, _, polished = cg.solve_geodesic_levenberg_marquardt(
            basis, orbits, pulled, max_steps=60, stagnation_window=20,
            initial_damping=1e-6, geodesic_threshold=0.0, penalty_margin=None,
            penalty_weight=0.0, require_interior=True, phase_label="polish",
        )
        residual, polished = cg.polish_minimum_norm_gauss_newton(
            basis, orbits, polished, max_steps=8, require_interior=True,
        )
        representatives = cg.decode_orbit_representatives(orbits, polished)[0]
        reached = base.boundary_distance(representatives)
        print("  penalty %g: residual %.3e, margin %.6g" % (penalty, residual, reached), flush=True)
        if residual < tol and reached > 0.0:
            return residual, reached, polished
    return None


def boundary_barrier_gradient(orbits, params, tau):
    """Gradient of sum over all nodes and barycentric coordinates of exp(-b_i / tau) with respect to params."""
    representatives, _, _, sizes = cg.decode_orbit_representatives(orbits, params)
    grad = np.zeros(len(params))
    offset = 0
    for index, orbit in enumerate(orbits):
        dof = orbit.spatial_dof
        if dof > 0:
            point = representatives[index]
            factors = -np.exp(-barycentric(point) / tau) / tau
            g_point = sizes[index] * (bary_gradients(len(point)).T @ factors)
            grad[offset:offset + dof] = orbit.subspace_basis.T @ g_point
        offset += dof + 1
    return grad


def nullspace_step(base, basis, orbits, params, tol, fraction, tau_factor):
    """Move along the null space of the moment Jacobian so that the outer nodes go inward.

    The descent direction of the boundary barrier is projected onto ker(J) (G = J J^T), so it
    keeps the moments to first order; minimum-norm Gauss-Newton removes the second-order error.
    The step is halved until the polished rule is exact, inside and has a larger margin."""
    residual, jacobian, representatives = cg.evaluate_residual_and_jacobian(basis, orbits, params)
    margin = base.boundary_distance(representatives)
    tau = tau_factor * max(abs(margin), 1e-12)
    interior = margin > 0.0
    grad = boundary_barrier_gradient(orbits, params, tau)
    gram = jacobian @ jacobian.T
    factor = cho_factor(gram, lower=True, check_finite=False)
    direction = -(grad - jacobian.T @ cho_solve(factor, jacobian @ grad, check_finite=False))
    # largest coordinate change of a representative per unit step
    trial = params + direction
    moved = cg.decode_orbit_representatives(orbits, trial)[0] - representatives
    largest = float(np.abs(moved).max())
    if not largest > 0.0:
        return None
    for _ in range(10):
        alpha = fraction * abs(margin) / largest
        candidate = params + alpha * direction
        residual, polished = cg.polish_minimum_norm_gauss_newton(
            basis, orbits, candidate, max_steps=20, require_interior=interior,
        )
        reached = base.boundary_distance(cg.decode_orbit_representatives(orbits, polished)[0])
        if residual < tol and reached > margin:
            return residual, reached, polished, fraction
        fraction *= 0.5
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rule", type=Path, help="symmetric PI or PO triangle or tetrahedron rule in atlas format")
    parser.add_argument("--symmetry", required=True, help="symmetry group of code/cubature_generic.py (triangle: chiral = C3, full = S3; tetrahedron: chiral = A4, full = S4)")
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--factor", type=float, default=2.0, help="growth of the target margin per step (default: 2)")
    parser.add_argument("--target-margin", type=float, default=0.0,
                        help="move mode: first target margin (default: --factor times the input margin)")
    parser.add_argument("--steps", type=int, default=6, help="largest number of steps (default: 6)")
    parser.add_argument("--tol", type=float, default=1e-13, help="residual of an accepted rule (default: 1e-13)")
    parser.add_argument("--mode", choices=("nullspace", "move"), default="nullspace",
                        help="nullspace: walk along the family (default); move: move the outer orbits and re-solve")
    parser.add_argument("--fraction", type=float, default=0.5,
                        help="nullspace mode: largest node move per step as a fraction of the margin (default: 0.5)")
    parser.add_argument("--tau-factor", type=float, default=0.1,
                        help="nullspace mode: barrier scale tau as a multiple of |margin| (default: 0.1)")
    args = parser.parse_args()
    if args.factor <= 1.0:
        parser.error("--factor must be larger than 1")
    symmetry = SYMMETRY_ALIASES.get(args.symmetry, args.symmetry)

    rule = unpack_rule(json.loads(args.rule.read_text()))
    if rule.get("domain") not in VOLUMES:
        parser.error("expected a triangle or tetrahedron rule")
    base, basis, orbits, volume = load_orbits(rule, symmetry)
    params = cg.pack_orbit_parameters(orbits)
    residual = float(np.linalg.norm(cg.evaluate_moment_residual(basis, orbits, params)))
    nodes = np.asarray(rule["nodes"], dtype=float)
    margin = base.boundary_distance(nodes)
    print("input: %d nodes, %d orbits, residual %.3e, margin %.6g, min weight %.6g"
          % (len(nodes), len(orbits), residual, margin, min(rule["weights"])), flush=True)
    if residual >= 1e-11:
        raise SystemExit("the input does not satisfy the symmetric moment equations")

    target = margin
    if args.target_margin > 0.0:
        target = args.target_margin / args.factor
    best = margin
    fraction = args.fraction
    for step in range(1, args.steps + 1):
        if args.mode == "nullspace":
            result = nullspace_step(base, basis, orbits, params, args.tol, fraction, args.tau_factor)
            if result is not None:
                # the next step starts twice as long as the accepted one (at most --fraction * 8)
                fraction = min(2.0 * result[3], 8.0 * args.fraction)
                result = result[:3]
        else:
            target *= args.factor
            result = pull_step(base, basis, orbits, params, target, args.tol, (1.0, 1e2, 1e4))
        if result is None or result[1] <= best * 1.001:
            print("step %d gave no larger margin; stop" % step, flush=True)
            break
        residual, reached, params = result
        best = reached
        quality = "PI" if reached > 0.0 else "PO"
        solution = cg._build_solution_if_positive(basis, orbits, params, residual, reached, quality)
        if solution is None or len(solution.weights) != len(nodes):
            print("step %d gave an invalid rule; stop" % step, flush=True)
            break
        scaled = solution.weights * volume
        monomial = cg.compute_monomial_residual("simplex", base.dimension, base.degree, solution.nodes, scaled)
        out = dict(rule)
        out["nodes"] = solution.nodes.tolist()
        out["weights"] = scaled.tolist()
        out["residual_reported"] = float(monomial)
        out["status"] = "numerical"
        out["quality"] = quality
        out["id"] = out["id"].replace("-PO-", "-%s-" % quality).replace("-PI-", "-%s-" % quality)
        path = Path("%s-%d.json" % (args.out_prefix, step))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dumps_rule(out).rstrip("\n") + "\n")
        print("step %d: margin %.6g, min weight %.6g, monomial residual %.3e -> %s"
              % (step, reached, float(scaled.min()), monomial, path), flush=True)
        target = max(target, reached)


if __name__ == "__main__":
    main()
