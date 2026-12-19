"""Thin out a solved square rule on the lattice R = 2^k - 1 down the nested chain R = 31, 15, 7, 3, 1.

Nodes are assigned one to one to the lattice points (optimal matching, minimal total distance) (angles theta = arccos(-x)). A node stays when its
lattice point belongs to the smaller lattice. The positions of the kept nodes are not changed;
the weights are recomputed by non-negative least squares on the D4 invariant moments, for every
degree. Reported: the highest degree with moment residual below --tol, and the residual per degree.

  python code/square_nested_thinning.py rule.json --rows 63 --out thinning.json
"""
import argparse
import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment, nnls

from square_nested_d4_chain import legendre_orthonormal


def level_member(i, j, rows, small):
    """Lattice point (i, j) of the lattice with `rows` rows belongs to the lattice with `small` rows."""
    step = (rows + 1) // (small + 1)
    if i % step or j % step:
        return False
    return ((i // step) + (j // step)) % 2 == 0


def orbit_key(x, y):
    a, b = sorted((abs(x), abs(y)), reverse=True)
    return (round(a, 9), round(b, 9))


def fit(nodes, deg):
    """Nonneg weights per D4 orbit for the invariant moments up to deg; returns (residual, weights, keys)."""
    orbits = {}
    for x, y in nodes:
        orbits.setdefault(orbit_key(x, y), []).append((x, y))
    keys = sorted(orbits)
    pr = [(a, b) for a in range(0, deg + 1, 2) for b in range(0, a + 1, 2) if a + b <= deg]
    A = np.array([a for a, b in pr])
    B = np.array([b for a, b in pr])
    cols = []
    for k in keys:
        pts = np.array(orbits[k])
        Px = legendre_orthonormal(deg, pts[:, 0])
        Py = legendre_orthonormal(deg, pts[:, 1])
        cols.append((Px[A] * Py[B]).sum(axis=1))
    M = np.array(cols).T
    target = np.zeros(len(pr))
    target[0] = 2.0
    scale = 1.0 / np.maximum(np.abs(M).max(axis=1), 1e-300)
    w, _ = nnls(M * scale[:, None], target * scale, maxiter=20000)
    res = np.abs(M @ w - target).max()
    return res, w, keys, orbits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rule")
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rule = json.load(open(args.rule))
    nodes = np.array(rule["nodes"])
    R = args.rows
    h = math.pi / (R + 1)
    th = np.arccos(-nodes[:, :2])
    lattice = np.array([(i, j) for i in range(1, R + 1) for j in range(1, R + 1) if (i + j) % 2 == 0])
    if len(lattice) != len(nodes):
        raise SystemExit("the rule does not have the number of nodes of the lattice")
    cost = np.hypot(th[:, None, 0] / h - lattice[None, :, 0], th[:, None, 1] / h - lattice[None, :, 1])
    rows_, cols_ = linear_sum_assignment(cost)
    idx = np.zeros((len(nodes), 2), dtype=int)
    idx[rows_] = lattice[cols_]
    dist = cost[rows_, cols_].max()
    print(f"rule degree {rule['degree']}, {len(nodes)} nodes, largest distance to the lattice {dist:.3f} rows")
    result = []
    small = R
    while small >= 1:
        keep = [k for k in range(len(nodes)) if level_member(int(idx[k, 0]), int(idx[k, 1]), R, small)]
        sub = [(nodes[k, 0], nodes[k, 1]) for k in keep]
        best = 0
        curve = {}
        top = 2 * rule["degree"]
        for deg in range(1, top):
            res, w, keys, orbits = fit(sub, deg)
            curve[deg] = res
            if res < args.tol:
                best = deg
            elif deg > best + 6:
                break
        print(f"R={small}: {len(sub)} nodes kept, highest degree with residual < {args.tol:g}: {best}; "
              f"residual at {best + 1}: {curve.get(best + 1, float('nan')):.1e}", flush=True)
        res, w, keys, orbits = fit(sub, best) if best else (0, None, None, None)
        result.append({"R": small, "N": len(sub), "degree": best, "residual_next": curve.get(best + 1)})
        small = (small - 1) // 2
    if args.out:
        json.dump(result, open(args.out, "w"))


if __name__ == "__main__":
    main()
