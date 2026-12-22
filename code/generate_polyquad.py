"""Generate numerically checked Polyquad candidates for atlas reference domains.

Requires numpy and polyquad (https://github.com/LMSD-KULeuven/polyquad).
This program does not certify rules; the atlas CI must prove each candidate.
"""
import argparse
from itertools import product
from math import factorial, isfinite
from fractions import Fraction
from functools import lru_cache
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


@lru_cache(maxsize=None)
def pyramid_shifted_integral(i, j, k):
    """Integral of P_i(x) P_j(y) P_k(2z-1) on the reference pyramid."""
    from pyramid import _terms

    if i % 2 or j % 2:
        return Fraction(0)
    out = Fraction(0)
    for a, ca in _terms(i):
        for b, cb in _terms(j):
            p = a + b + 2
            if p >= k:
                zint = Fraction((-1)**k * factorial(p)**2,
                                factorial(p-k) * factorial(p+k+1))
                out += 4 * ca * cb * zint / ((a+1) * (b+1))
    return out


def legendre_basis(domain, degree, points):
    """Bounding-box Legendre products: stable even outside the polytope."""
    from verify_rigorous import exact_integrals, legendre_float

    idx = list(powers_up_to(points.shape[1], degree))
    powers = np.asarray(idx)
    coords = points.copy()
    if domain in ("triangle", "tetra"):
        coords = 2 * coords - 1
    elif domain == "pyramid":
        coords[:, 2] = 2 * coords[:, 2] - 1
    matrix = np.ones((len(idx), len(points)))
    for c in range(points.shape[1]):
        table = np.asarray(legendre_float(coords[:, c], degree))
        matrix *= table[powers[:, c]]
    moments = (list(map(lambda a: pyramid_shifted_integral(*a), idx))
               if domain == "pyramid" else exact_integrals(domain, idx))
    return matrix, np.asarray(moments, dtype=float)


def polish_weights(domain, degree, points, weights):
    """Re-solve moments on the upstream nodes, changing no coordinates."""
    from scipy.linalg import solve, lstsq

    matrix, moments = legendre_basis(domain, degree, points)
    if matrix.shape[0] == matrix.shape[1]:
        polished = solve(matrix, moments)
    else:
        polished = lstsq(matrix, moments, lapack_driver="gelsy")[0]
    residual = float(np.max(np.abs(matrix @ polished - moments)))
    if not np.all(np.isfinite(polished)) or residual > 1e-12 * exact_moment(domain, (0,) * points.shape[1]):
        raise ValueError(f"Legendre weight polish residual {residual:.3g}")
    return polished


@lru_cache(maxsize=1)
def _legendre_grid_points(dim, degree, max_matrix_mib):
    """Polyquad-style pivoted QR on the same tensor Legendre-root grid.

    This is an alternative implementation of the published node-selection
    approach, with an orthonormal Legendre instead of monomial Vandermonde.
    Its selected nodes need not match upstream Polyquad.
    """
    from math import comb
    from scipy.special import roots_legendre
    from scipy.linalg.lapack import dgeqp3
    from verify_rigorous import legendre_float

    m = comb(degree + dim, dim)
    n = (degree + 1)**dim
    matrix_bytes = 8 * m * n
    if matrix_bytes > max_matrix_mib * 2**20:
        raise MemoryError(f"Vandermonde alone requires {matrix_bytes / 2**30:.2f} GiB")
    roots = roots_legendre(degree + 1)[0]
    grid = np.column_stack([v.ravel() for v in np.meshgrid(*([roots] * dim))])
    idx = np.array(list(powers_up_to(dim, degree)))
    tables = [np.asarray(legendre_float(grid[:, c], degree)) for c in range(dim)]
    matrix = np.empty((m, n), dtype=float, order="F")
    block = max(1, min(64, 2**20 // n))
    for j in range(0, m, block):
        sub = idx[j:j+block]
        values = matrix[j:j+len(sub)]
        values[:] = tables[0][sub[:, 0]]
        for c in range(1, dim):
            values *= tables[c][sub[:, c]]
        values *= np.sqrt(np.prod(2*sub+1, axis=1))[:, None]
    _, _, _, work, info = dgeqp3(matrix, lwork=-1, overwrite_a=1)
    if info != 0:
        raise ValueError(f"QR workspace query failed: {info}")
    fac, pivots, _, _, info = dgeqp3(matrix, lwork=int(work[0]), overwrite_a=1)
    if info != 0:
        raise ValueError(f"Pivoted QR failed: {info}")
    selected = grid[pivots[:m] - 1]
    del fac, matrix, tables
    return selected


def legendre_grid_nodes(domain, degree, max_matrix_mib):
    vertices, _ = geometry(domain)
    low, high = vertices.min(0), vertices.max(0)
    selected = _legendre_grid_points(vertices.shape[1], degree, max_matrix_mib)
    return low + (selected + 1) * (high - low) / 2


def generate(domain, degree, tolerance, polish_legendre=False, legendre_qr=False, max_matrix_mib=3072, rotate_degrees=0.):
    import polyquad
    from importlib.metadata import version

    if degree < 1:
        raise ValueError("degree must be positive")
    if domain == "tetrahedron":
        domain = "tetra"

    vertices, faces = geometry(domain)
    rotation = None
    if rotate_degrees:
        if vertices.shape[1] != 2 or legendre_qr:
            raise ValueError("Rotation currently supports the upstream 2D generator only")
        angle = np.deg2rad(rotate_degrees)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        vertices = vertices @ rotation.T
    if legendre_qr:
        points = legendre_grid_nodes(domain, degree, max_matrix_mib)
        weights = polish_weights(domain, degree, points, np.zeros(len(points)))
    elif vertices.shape[1] == 2:
        points, weights = polyquad.get_quadrature_2d(
            degree, vertices, faces, mapping=True)
    else:
        points, weights = polyquad.get_quadrature_3d(
            degree, vertices, faces, mapping=True)
    points = np.asarray(points, dtype=float)
    if rotation is not None:
        points = points @ rotation
    weights = np.asarray(weights, dtype=float).reshape(-1)
    dimension = vertices.shape[1]
    if points.ndim != 2 or points.shape[1] != dimension:
        raise ValueError("Unexpected Polyquad point array shape")
    if len(points) != len(weights) or not len(weights):
        raise ValueError("Unexpected Polyquad weights array shape")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(weights)):
        raise ValueError("Nonfinite nodes or weights")

    if polish_legendre and not legendre_qr:
        weights = polish_weights(domain, degree, points, weights)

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
        "method": ("Polyquad method (Langlois et al.); alternative orthonormal Legendre-grid QR implementation, "
                   "not upstream monomial QR. Weights from analytic Legendre moments." if legendre_qr else
                   f"LMSD-KULeuven/polyquad {version('polyquad')} bounding-box polytopal quadrature." +
                   (" Weights recomputed on the same upstream nodes in the bounding-box Legendre basis."
                    if polish_legendre else "") +
                   (f" Geometry rotated by {rotate_degrees:g} degrees before tight bounding-box mapping, then nodes rotated back."
                    if rotation is not None else "")),
        "source": "Langlois et al., Engineering with Computers 41 (2025), 1211–1224 (online 2024), DOI: 10.1007/s00366-024-02080-1",
        "reproduce": {
            "script": "code/generate_polyquad.py",
            "seed": None,
            "command": f"python code/generate_polyquad.py {domain} {degree}" +
                       (" --legendre-qr" if legendre_qr else " --polish-legendre" if polish_legendre else "") +
                       (f" --rotate-degrees {rotate_degrees:g}" if rotation is not None else "")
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
    parser.add_argument("--polish-legendre", action="store_true",
                        help="Recompute weights on the upstream nodes using Legendre moments")
    parser.add_argument("--legendre-qr", action="store_true",
                        help="Use alternative Legendre-basis pivoted QR on the Polyquad grid")
    parser.add_argument("--max-matrix-mib", type=float, default=3072,
                        help="Memory guard for one dense Legendre QR input matrix")
    parser.add_argument("--rotate-degrees", type=float, default=0.,
                        help="Rotate a 2D reference geometry before upstream mapping, then rotate points back")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=1e-11)
    args = parser.parse_args()
    if args.degree < 1:
        parser.error("degree must be positive")
    if not (0 < args.tolerance < 1):
        parser.error("tolerance must be between zero and one")
    if args.domain == "tetrahedron":
        args.domain = "tetra"
    rule, residual = generate(args.domain, args.degree, args.tolerance, args.polish_legendre,
                              args.legendre_qr, args.max_matrix_mib, args.rotate_degrees)
    out = args.out or (Path(__file__).resolve().parents[1] / "rules" /
                       "polyquad" / args.domain / (rule["id"] + ".json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_rule(out, rule)
    print(f"{out}: {rule['points']} nodes, quality {rule['quality']}, "
          f"max normalized moment residual {residual:.3g} (numerical only)")


if __name__ == "__main__":
    main()
