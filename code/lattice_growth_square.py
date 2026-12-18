"""lattice_growth_square: grow a point pattern around the centre of the square and test which degree it reaches (experiment).

Pattern: in angle coordinates (x = cos(t)) the square is [0, pi]^2. The first point is the centre; every next point is the grid point of the angle square
with the largest distance to all points so far, where the boundary acts as a mirror (every point also counts with its reflections at t = 0 and t = pi).
So the points keep about the same distance to each other and to the boundary, like the Gauss nodes do. No random numbers, no symmetry, no tuning.
For a degree d the pattern with N = Z(d) points (counting value Z of the square) is the single start of one Levenberg-Marquardt solve (positions and weights free,
weights >= 1e-9, nodes inside the square). The program reports whether it converged to a rule with positive weights.

Usage: python code/lattice_growth_square.py --degrees 5 7 9 11 --out growth.jsonl [--count-offset 0]
"""
import argparse
import json
import math
import sys
import time

import numpy as np
from scipy.optimize import least_squares

HERE = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
sys.path.insert(0, HERE)
from nested_square_extension import basis_indices, basis_values_and_gradients, moment_target


def counting_value(n):
    """Z of the square for degree n (unsymmetric counting value of the atlas)."""
    r = n % 6
    if r in (1, 3):
        return (n * n + 2 * n + 3) // 6
    if r == 5:
        return (n * n + 2 * n + 1) // 6
    if r == 0:
        return (n * n + 3 * n + 6) // 6
    return (n * n + 3 * n + 2) // 6


def grow_pattern(count, grid=161):
    """Points in angle coordinates (t1, t2) in (0, pi)^2 grown from the centre by farthest-point insertion with mirrored boundary."""
    axis = np.linspace(0.0, math.pi, grid)[1:-1]
    cand = np.array([[a, b] for a in axis for b in axis])
    shifts = [(sa, sb) for sa in (0, 1, 2) for sb in (0, 1, 2)]

    def images(p):
        out = []
        for sa, sb in shifts:
            a = p[0] if sa == 0 else (-p[0] if sa == 1 else 2 * math.pi - p[0])
            b = p[1] if sb == 0 else (-p[1] if sb == 1 else 2 * math.pi - p[1])
            out.append((a, b))
        return np.array(out)

    points = [np.array([math.pi / 2, math.pi / 2])]
    distance = np.full(len(cand), np.inf)
    for q in images(points[0]):
        distance = np.minimum(distance, np.linalg.norm(cand - q, axis=1))
    while len(points) < count:
        k = int(np.argmax(distance))
        p = cand[k]
        points.append(p)
        for q in images(p):
            distance = np.minimum(distance, np.linalg.norm(cand - q, axis=1))
    return np.array(points)


def solve(points_xy, degree, maxit):
    n = len(points_xy)
    indices = basis_indices(degree)
    target = moment_target(indices)
    variables = np.concatenate([np.full(n, 1.0 / n), points_xy.ravel()])

    def residual(v):
        values, _, _ = basis_values_and_gradients(v[n:].reshape(n, 2), degree, indices)
        return values.T @ v[:n] - target

    def jacobian(v):
        values, gx, gy = basis_values_and_gradients(v[n:].reshape(n, 2), degree, indices)
        jac = np.zeros((len(indices), len(v)))
        jac[:, :n] = values.T
        jac[:, n::2] = gx.T * v[:n]
        jac[:, n + 1::2] = gy.T * v[:n]
        return jac

    lower = np.concatenate([np.full(n, 1e-9), np.full(2 * n, -0.9999)])
    upper = np.concatenate([np.full(n, np.inf), np.full(2 * n, 0.9999)])
    result = least_squares(residual, variables, jac=jacobian, bounds=(lower, upper), method="trf", max_nfev=maxit, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return result.x[:n], result.x[n:].reshape(n, 2), float(np.max(np.abs(result.fun)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degrees", type=int, nargs="+", default=[])
    ap.add_argument("--counts", type=int, nargs="+", default=[], help="point counts: for each N the degrees from the counting limit downwards are tried, the first solved one is reported")
    ap.add_argument("--span", type=int, default=6, help="how many degrees below the counting limit are tried per N")
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--count-offset", type=int, default=0, help="N = Z(d) + offset")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    for count in args.counts:
        limit = max(d for d in range(1, 400) if counting_value(d) <= count + 3)
        theta = grow_pattern(count)
        start = np.cos(theta)
        best = None
        for degree in range(limit, max(0, limit - args.span), -1):
            started = time.time()
            weights, points, res = solve(start, degree, args.maxit)
            ok = res < 1e-13
            print("N = %d, degree %d: residual %.2e, min weight %.2e (%.0f s) %s" % (count, degree, res, weights.min(), time.time() - started, "SOLVED" if ok else ""), flush=True)
            if ok:
                best = degree
                with open(args.out, "a", encoding="utf8") as fh:
                    fh.write(json.dumps({"degree": degree, "N": count, "residual": res, "solved": True, "start": start.tolist(), "points": np.column_stack([points, weights * 4.0]).tolist()}) + "\n")
                break
        print("N = %d: highest degree reached %s" % (count, best), flush=True)
    for degree in args.degrees:
        count = counting_value(degree) + args.count_offset
        started = time.time()
        theta = grow_pattern(count)
        start = np.cos(theta)
        weights, points, res = solve(start, degree, args.maxit)
        moved = float(np.mean(np.linalg.norm(points - start, axis=1)))
        ok = res < 1e-13
        print("degree %d, N = %d: residual %.2e, min weight %.2e, mean move %.3f (%.0f s) %s" % (degree, count, res, weights.min(), moved, time.time() - started, "SOLVED" if ok else ""), flush=True)
        with open(args.out, "a", encoding="utf8") as fh:
            fh.write(json.dumps({"degree": degree, "N": count, "residual": res, "solved": ok, "start": start.tolist(), "points": np.column_stack([points, weights * 4.0]).tolist()}) + "\n")


if __name__ == "__main__":
    main()
