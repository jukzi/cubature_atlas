"""Generate numerically checked Polyquad candidates for atlas reference domains.

Requires numpy and polyquad (https://github.com/LMSD-KULeuven/polyquad).
This program does not certify rules; the atlas CI must prove each candidate.
"""
import argparse
from itertools import product
from math import factorial, isfinite
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import write_rule
from pyramid import margin as pyramid_margin, moment as pyramid_moment


def geometry(domain):
    if domain == "triangle":
        vertices = np.array([[0., 0.], [1., 0.], [0., 1.]])
        return vertices, np.array([0, 1, 2])
    if domain == "square":
        vertices = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
        return vertices, np.array([0, 1, 2, 3])
    if domain == "tetra":
        vertices = np.array([[0., 0., 0.], [1., 0., 0.],
                             [0., 1., 0.], [0., 0., 1.]])
        return vertices, np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    if domain == "cube":
        vertices = np.array(list(product([-1., 1.], repeat=3)))
        return vertices, np.array([[0, 2, 6, 4], [1, 5, 7, 3],
                                   [0, 4, 5, 1], [2, 3, 7, 6],
                                   [0, 1, 3, 2], [4, 6, 7, 5]])
    if domain == "pyramid":
        vertices = np.array([[-1., -1., 0.], [1., -1., 0.],
                             [1., 1., 0.], [-1., 1., 0.], [0., 0., 1.]])
        # Split the planar base into triangles for a uniform integer face array.
        return vertices, np.array([[0, 2, 1], [0, 3, 2], [0, 1, 4],
                                   [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    raise ValueError(domain)


def exact_moment(domain, powers):
    if domain == "pyramid":
        return float(pyramid_moment(*powers))
    if domain in ("triangle", "tetra"):
        result = 1
        for exponent in powers:
            result *= factorial(exponent)
        return result / factorial(sum(powers) + len(powers))
    result = 1.
    for exponent in powers:
        if exponent % 2:
            return 0.
        result *= 2. / (exponent + 1)
    return result


def powers_up_to(dimension, degree):
    for powers in product(range(degree + 1), repeat=dimension):
        if sum(powers) <= degree:
            yield powers


def inside(domain, point, tol=1e-12):
    if domain == "pyramid":
        return pyramid_margin(*point) >= -tol
    if domain in ("square", "cube"):
        return all(-1. - tol <= x <= 1. + tol for x in point)
    return all(x >= -tol for x in point) and sum(point) <= 1. + tol


def generate(domain, degree, tolerance):
    import polyquad
    from importlib.metadata import version

    if degree < 1:
        raise ValueError("degree must be positive")
    if domain == "tetrahedron":
        domain = "tetra"

    vertices, faces = geometry(domain)
    if vertices.shape[1] == 2:
        points, weights = polyquad.get_quadrature_2d(
            degree, vertices, faces, mapping=True)
    else:
        points, weights = polyquad.get_quadrature_3d(
            degree, vertices, faces, mapping=True)
    points = np.asarray(points, dtype=float)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    dimension = vertices.shape[1]
    if points.ndim != 2 or points.shape[1] != dimension:
        raise ValueError("Unexpected Polyquad point array shape")
    if len(points) != len(weights) or not len(weights):
        raise ValueError("Unexpected Polyquad weights array shape")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(weights)):
        raise ValueError("Nonfinite nodes or weights")

    volume = exact_moment(domain, (0,) * dimension)
    # Numerical zeros do not represent integration points. Remove them
    # before classifying and independently recheck every moment.
    keep = np.abs(weights) > 1e-14 * volume
    points, weights = points[keep], weights[keep]
    if not len(weights):
        raise ValueError("No nonzero quadrature weights")
    worst = 0.
    for powers in powers_up_to(dimension, degree):
        values = np.prod(points ** np.asarray(powers), axis=1)
        estimate = float(np.dot(weights, values))
        error = abs(estimate - exact_moment(domain, powers)) / volume
        worst = max(worst, error)
    if not isfinite(worst) or worst > tolerance:
        raise ValueError(
            f"Moment residual {worst:.3g} exceeds tolerance {tolerance:.3g}")

    positive = bool(np.all(weights > 0.))
    interior = all(inside(domain, point) for point in points)
    quality = ("P" if positive else "N") + ("I" if interior else "O")
    codes = {"triangle": "T2", "square": "C2",
             "tetra": "T3", "cube": "C3", "pyramid": "P3"}
    identifier = f"CA-{codes[domain]}-{degree:02d}-{len(weights)}-{quality}-PQ"
    rule = {
        "id": identifier,
        "family": "polyquad",
        "domain": domain,
        "dimension": dimension,
        "degree": degree,
        "points": len(weights),
        "quality": quality,
        "origin": "found",
        "author": "ChatGPT (using Polyquad by Langlois et al.)",
        "method": f"LMSD-KULeuven/polyquad {version('polyquad')} bounding-box polytopal quadrature.",
        "source": "Langlois et al., Engineering with Computers 41 (2025), 1211–1224 (online 2024), DOI: 10.1007/s00366-024-02080-1",
        "reproduce": {
            "script": "code/generate_polyquad.py",
            "seed": None,
            "command": f"python code/generate_polyquad.py {domain} {degree}"
        },
        "status": "proposed",
        "nodes": [[float(x) for x in point] for point in points],
        "weights": [float(w) for w in weights],
    }
    return rule, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["triangle", "square", "tetra", "tetrahedron", "cube", "pyramid"])
    parser.add_argument("degree", type=int)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=1e-11)
    args = parser.parse_args()
    if args.degree < 1:
        parser.error("degree must be positive")
    if not (0 < args.tolerance < 1):
        parser.error("tolerance must be between zero and one")
    if args.domain == "tetrahedron":
        args.domain = "tetra"
    rule, residual = generate(args.domain, args.degree, args.tolerance)
    out = args.out or (Path(__file__).resolve().parents[1] / "rules" /
                       "polyquad" / args.domain / (rule["id"] + ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_rule(out, rule)
    print(f"{out}: {rule['points']} nodes, quality {rule['quality']}, "
          f"max normalized moment residual {residual:.3g} (numerical only)")


if __name__ == "__main__":
    main()
