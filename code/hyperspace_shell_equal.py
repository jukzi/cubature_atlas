"""Concentric full-B4 equal-weight rules for the four-dimensional Gaussian measure.

Degree 5: exact analytic radial moments with three shell orbits.
Degree 7: constrained Hermite moment fitting in a compact shell-orbit layout.
The rounded warm coordinates in the degree-7 layout are initial guesses from
an earlier random orbit search, not stored exact coordinates or weights.
"""
import argparse
import itertools
import math
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

import gaussian_symmetric_search as symmetric

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_atlas as atlas
from rule_io import write_rule

DOMAIN = "hyperspace_gauss"
FAMILY = "equal_weights"
VOLUME = math.pi**2
LAYOUT_7 = ((1,), (2,), (2,), (3,), (3, 1), (3, 1), (4,))
# Gaps between the positive coordinates of each orbit representative.
START_7 = (2.17, 0.81, 1.55, 0.71, 0.52, 0.001, 0.24, 0.85, 1.09)


def expand_orbit(multiplicities, positive):
    """Expand a representative into its distinct signed permutations."""
    representative = [0.0] * (4 - sum(multiplicities))
    for value, count in zip(positive, multiplicities):
        representative.extend([float(value)] * count)
    points = set()
    for permutation in set(itertools.permutations(representative)):
        for signs in itertools.product((-1, 1), repeat=4):
            points.add(tuple(sign * value for sign, value in zip(signs, permutation)))
    return np.asarray(sorted(points))


def degree_five():
    """Solve the first two Gamma(2) radial moments and fourth-order anisotropy."""
    count = 40
    axis_squared_radius = math.sqrt(count / 4)
    sum_squared = (2 * count - 8 * axis_squared_radius) / 16
    sum_fourth = (6 * count - 8 * axis_squared_radius**2) / 16
    difference = math.sqrt(2 * sum_fourth - sum_squared**2)
    inner_squared_radius = (sum_squared - difference) / 2
    outer_squared_radius = (sum_squared + difference) / 2
    axes = np.vstack((np.eye(4), -np.eye(4)))
    cube = np.asarray(list(itertools.product((-1, 1), repeat=4))) / 2
    return np.vstack((
        axes * math.sqrt(axis_squared_radius),
        cube * math.sqrt(inner_squared_radius),
        cube * math.sqrt(outer_squared_radius),
    ))


def fit_layout(layout, start, degree, minimum_gap=1e-6):
    """Fit the normalized invariant Hermite moments with equal masses fixed."""
    sizes = [symmetric.orbit_size(4, shape) for shape in layout]
    count = sum(sizes)
    coordinates, starts = symmetric.parameters(layout, 4)
    equations = symmetric.equations(4, degree)
    values = np.zeros(sum(len(shape) + 1 for shape in layout))
    free = []
    for shape, offset, size in zip(layout, starts, sizes):
        free.extend(range(offset, offset + len(shape)))
        values[offset + len(shape)] = size / count
    free = np.asarray(free, dtype=int)

    def evaluate(gaps, derivative=False):
        values[free] = gaps
        residual, jacobian = symmetric.invariant_system(
            values, coordinates, starts, equations, degree
        )
        return jacobian[:, free] if derivative else residual

    start = np.maximum(np.asarray(start, dtype=float), minimum_gap * 1.001)
    fit = least_squares(
        evaluate, start, jac=lambda gaps: evaluate(gaps, True),
        bounds=(minimum_gap, 10.0), max_nfev=500,
        ftol=1e-14, xtol=1e-14, gtol=1e-14,
    )
    nodes = []
    offset = 0
    for shape in layout:
        positive = np.cumsum(fit.x[offset:offset + len(shape)])
        nodes.append(expand_orbit(shape, positive))
        offset += len(shape)
    return np.vstack(nodes), float(np.max(np.abs(fit.fun))), fit.x


def degree_seven(seed):
    """Recreate a compact 232-node shell layout and spread near-colliding strata."""
    nodes, residual, gaps = fit_layout(LAYOUT_7, START_7, 7)
    if residual > 1e-12:
        raise RuntimeError(f"Initial layout failed: {residual:.3g}")
    rng = np.random.default_rng(seed)
    best = None
    for attempt in range(10):
        start = gaps if attempt == 0 else gaps + rng.normal(0.0, 0.15, len(gaps))
        points, error, _ = fit_layout(LAYOUT_7, start, 7, minimum_gap=0.02)
        separation = float(pdist(points).min())
        if error <= 1e-12 and separation > 0.01:
            best = points
            break
    if best is None:
        raise RuntimeError("Compact layout failed the orbit-spacing acceptance criterion")
    return best


def record(degree, nodes, seed):
    count = len(nodes)
    rid = f"CA-E4-{degree:02d}-{count}-PI-EQW"
    weights = np.full(count, VOLUME / count)
    residual = atlas.moment_residual(DOMAIN, degree, nodes, weights)
    if residual > atlas.RES_TOL or pdist(nodes).min() <= 1e-3:
        raise RuntimeError(f"Numerical moment or separation check failed: {residual:.3g}")
    if degree == 5:
        method = (
            "Exact three-shell B4 layout: one 8-axis and two 16-vertex cube-direction "
            "shells. Squared radii solve normalized Gamma(2) first and second moments "
            "and fourth-order anisotropy exactly."
        )
    else:
        method = (
            "Increased orbit strata separation and attempted whole-orbit deletion; "
            "Fully signed-permutation invariant equal-weight fit of distinct concentric "
            "shell orbits, with normalized Hermite moments."
        )
    command = shlex.join([
        "python", "code/hyperspace_shell_equal.py", "--degree", str(degree),
        "--seed", str(seed), "--out", "results",
    ])
    result = dict(
        id=rid, domain=DOMAIN, dimension=4, family=FAMILY, degree=degree,
        points=count, quality="PI", origin="found", status="proposed",
        author="ChatGPT", method=method,
        reproduce=dict(script="code/hyperspace_shell_equal.py", seed=seed, command=command),
        nodes=nodes.tolist(), weights=weights.tolist(),
    )
    if atlas.rule_symmetry_key(result) != "full":
        raise RuntimeError("The resulting rule lost full B4 symmetry")
    return result, residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, choices=(5, 7), required=True)
    parser.add_argument("--seed", type=int, default=2782)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    nodes = degree_five() if args.degree == 5 else degree_seven(args.seed)
    result, residual = record(args.degree, nodes, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (result["id"] + ".json")
    write_rule(path, result)
    radii, multiplicities = np.unique(np.round(np.linalg.norm(nodes, axis=1), 10),
                                      return_counts=True)
    print(result["id"], "raw residual", residual, "separation", pdist(nodes).min())
    print("shells", list(zip(radii, multiplicities)))


if __name__ == "__main__":
    main()
