"""nested_square_extension: Patterson-style extension of square rules (experiment).

A positive interior rule R of degree d on [-1, 1]^2 with nodes X is extended to degree d2 > d: the positions of X stay fixed, all weights are free,
p new nodes (free positions and weights) are added so that the moment equations up to degree d2 hold. The new nodes start at the points of a grid that
are farthest from the existing nodes (greedy, deterministic, no random numbers). p starts at the count ceil((M(d2) - N) / 3) and grows until the solver
converges to a rule with positive weights and nodes inside the square (smallest p that works, at most --extra more).
M(d) = (d + 1)(d + 2) / 2 is the number of moment equations without symmetry.

Usage: python code/nested_square_extension.py --start rules/.../CA-C2-11-24-PI-MPC.json --degrees 13 15 17 --out nested.jsonl
Every successful step is appended to --out as one JSON line (start rule, degree, node count, new nodes, weights, residual).
"""
import argparse
import json
import sys
import time

import numpy as np
from scipy.optimize import least_squares


def legendre_matrix(x, degree):
    """Orthonormal (w.r.t. the measure dx/2) Legendre values P_0..P_degree at x, shape (len(x), degree + 1)."""
    values = np.zeros((len(x), degree + 1))
    values[:, 0] = 1.0
    if degree >= 1:
        values[:, 1] = x
    for k in range(1, degree):
        values[:, k + 1] = ((2 * k + 1) * x * values[:, k] - k * values[:, k - 1]) / (k + 1)
    scale = np.sqrt(2.0 * np.arange(degree + 1) + 1.0)
    return values * scale


def basis_indices(degree):
    return [(i, j) for total in range(degree + 1) for i in range(total + 1) for j in [total - i]]


def basis_values_and_gradients(points, degree, indices):
    """Values and both partial derivatives of the orthonormal product basis at the points."""
    x = points[:, 0]
    y = points[:, 1]
    px = legendre_matrix(x, degree)
    py = legendre_matrix(y, degree)
    h = 1e-7
    dpx = (legendre_matrix(np.clip(x + h, -2, 2), degree) - legendre_matrix(x - h, degree)) / (2 * h)
    dpy = (legendre_matrix(np.clip(y + h, -2, 2), degree) - legendre_matrix(y - h, degree)) / (2 * h)
    ii = np.array([i for i, _ in indices])
    jj = np.array([j for _, j in indices])
    values = px[:, ii] * py[:, jj]
    gx = dpx[:, ii] * py[:, jj]
    gy = px[:, ii] * dpy[:, jj]
    return values, gx, gy


def moment_target(indices):
    """Exact integral (dx dy / 4 normalised): 1 for the constant, 0 otherwise."""
    target = np.zeros(len(indices))
    target[0] = 1.0
    return target


def farthest_points(existing, count):
    """Greedy farthest-point choice from a fixed fine grid (deterministic)."""
    axis = np.linspace(-0.97, 0.97, 61)
    grid = np.array([[a, b] for a in axis for b in axis])
    distance = np.min(np.linalg.norm(grid[:, None, :] - existing[None, :, :], axis=2), axis=1)
    chosen = []
    for _ in range(count):
        k = int(np.argmax(distance))
        chosen.append(grid[k])
        distance = np.minimum(distance, np.linalg.norm(grid - grid[k], axis=1))
    return np.array(chosen)


def extend(nodes, weights, degree, new_count, maxit, free_weights=False):
    """Solve for the free weights of the old nodes and the positions and weights of new_count new nodes."""
    n_old = len(nodes)
    indices = basis_indices(degree)
    target = moment_target(indices)
    old_values, _, _ = basis_values_and_gradients(nodes, degree, indices)
    start_new = farthest_points(nodes, new_count)
    w_new = np.full(new_count, np.mean(weights) * 0.5)
    variables = np.concatenate([weights, w_new, start_new.ravel()])

    def unpack(v):
        return v[:n_old], v[n_old:n_old + new_count], v[n_old + new_count:].reshape(new_count, 2)

    def residual(v):
        wo, wn, pn = unpack(v)
        values, _, _ = basis_values_and_gradients(pn, degree, indices)
        return old_values.T @ wo + values.T @ wn - target

    def jacobian(v):
        wo, wn, pn = unpack(v)
        values, gx, gy = basis_values_and_gradients(pn, degree, indices)
        jac = np.zeros((len(indices), len(v)))
        jac[:, :n_old] = old_values.T
        jac[:, n_old:n_old + new_count] = values.T
        for k in range(new_count):
            jac[:, n_old + new_count + 2 * k] = gx[k] * wn[k]
            jac[:, n_old + new_count + 2 * k + 1] = gy[k] * wn[k]
        return jac

    floor = -np.inf if free_weights else 1e-9
    lower = np.concatenate([np.full(n_old + new_count, floor), np.full(2 * new_count, -0.999)])
    upper = np.concatenate([np.full(n_old + new_count, np.inf), np.full(2 * new_count, 0.999)])
    variables = np.clip(variables, np.where(np.isinf(lower), -1e30, lower + 1e-12), upper - 1e-12)
    result = least_squares(residual, variables, jac=jacobian, bounds=(lower, upper), method="trf", max_nfev=maxit, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    wo, wn, pn = unpack(result.x)
    return wo, wn, pn, float(np.max(np.abs(result.fun)))


def extend_varpro(nodes, degree, new_count, maxit, nonneg):
    """Variable projection: the weights of all nodes follow from the positions of the new nodes by (non-negative) least squares."""
    from scipy.optimize import nnls
    indices = basis_indices(degree)
    target = moment_target(indices)
    old_values, _, _ = basis_values_and_gradients(nodes, degree, indices)
    start_new = farthest_points(nodes, new_count)

    def weights_for(pos):
        values, _, _ = basis_values_and_gradients(pos.reshape(-1, 2), degree, indices)
        matrix = np.hstack([old_values.T, values.T])
        if nonneg:
            w, _ = nnls(matrix, target, maxiter=50 * matrix.shape[1])
        else:
            w = np.linalg.lstsq(matrix, target, rcond=None)[0]
        return w, matrix

    def residual(pos):
        w, matrix = weights_for(pos)
        return matrix @ w - target

    result = least_squares(residual, start_new.ravel(), bounds=(-0.999, 0.999), method="trf", max_nfev=maxit, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    w, matrix = weights_for(result.x)
    n_old = len(nodes)
    return w[:n_old], w[n_old:], result.x.reshape(-1, 2), float(np.max(np.abs(matrix @ w - target)))


def load_rule(path):
    data = json.load(open(path, encoding="utf8"))
    rows = np.array(data["nodes"], dtype=float)
    weights = rows[:, 2] / 4.0
    return rows[:, :2], weights, data["degree"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="square rule file (atlas format)")
    ap.add_argument("--degrees", type=int, nargs="+", required=True, help="degrees of the ladder, in order")
    ap.add_argument("--extra", type=int, default=6, help="how many more new nodes than the count estimate may be tried")
    ap.add_argument("--free-weights", action="store_true", help="allow negative weights (feasibility test of the nested system)")
    ap.add_argument("--varpro", choices=["free", "nonneg"], help="variable projection over the new positions only (weights by least squares)")
    ap.add_argument("--maxit", type=int, default=400)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    nodes, weights, degree = load_rule(args.start)
    print("start", args.start, "degree", degree, "nodes", len(nodes), flush=True)
    for target in args.degrees:
        moments = (target + 1) * (target + 2) // 2
        base = max(1, -(-(moments - len(nodes)) // 3))
        done = False
        for p in range(base, base + args.extra + 1):
            started = time.time()
            if args.varpro:
                wo, wn, pn, res = extend_varpro(nodes, target, p, args.maxit, args.varpro == "nonneg")
            else:
                wo, wn, pn, res = extend(nodes, weights, target, p, args.maxit, args.free_weights)
            print("degree %d, add %d: residual %.2e, min weight %.2e (%.0f s)" % (target, p, res, min(wo.min(), wn.min()), time.time() - started), flush=True)
            if res < 1e-13:
                nodes = np.vstack([nodes, pn])
                weights = np.concatenate([wo, wn])
                with open(args.out, "a", encoding="utf8") as fh:
                    fh.write(json.dumps({"start": args.start, "degree": target, "nodes": len(nodes), "added": p, "estimate": base, "residual": res, "points": np.column_stack([nodes, weights * 4.0]).tolist()}) + "\n")
                done = True
                break
        if not done:
            print("no convergence for degree", target)
            sys.exit(1)


if __name__ == "__main__":
    main()
