"""Go down a chain of atlas square rules by thinning out the largest one (backward nested chain).

The nodes of the rule with the highest degree are kept as they are. For the next smaller atlas
rule (e.g. degree 49) every node of that rule is matched to the closest node of the current
set (optimal one-to-one matching in the angle square theta = arccos(-x), minimal total distance);
the matched nodes are the next, smaller set, which is a subset of the larger one. The weights of
each set are recomputed with non-negative least squares on all moments, the highest degree with
residual below --tol is reported. The chain ends at a rule with a node in the centre (degree 1).

  python code/square_nested_atlas_thinning.py --chain 101:1741 49:417 25:113 13:33 5:7 1:1 --out chain.json
"""
import argparse
import glob
import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment, nnls

from square_nested_d4_chain import legendre_orthonormal


def load_rule(degree, points):
    for f in sorted(glob.glob("rules/*/square/CA-C2-%02d-%d-*.json" % (degree, points))):
        r = json.load(open(f))
        if r["quality"] == "PI":
            return np.array(r["nodes"])
    raise SystemExit("no PI square rule %d/%d" % (degree, points))


def fit(xy, deg):
    """Non-negative weights for the moments up to deg; returns (max residual, weights)."""
    pr = [(a, b) for a in range(deg + 1) for b in range(deg + 1 - a)]
    A = np.array([a for a, b in pr])
    B = np.array([b for a, b in pr])
    Px = legendre_orthonormal(deg, xy[:, 0])
    Py = legendre_orthonormal(deg, xy[:, 1])
    M = Px[A] * Py[B]
    target = np.zeros(len(pr))
    target[0] = 2.0
    w, _ = nnls(M, target, maxiter=50 * M.shape[1])
    return np.abs(M @ w - target).max(), w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chain", nargs="+", required=True, help="degree:points of the atlas rules, largest first")
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    chain = [tuple(int(t) for t in c.split(":")) for c in args.chain]
    current = load_rule(*chain[0])[:, :2]
    result = []
    for k, (deg_rule, pts) in enumerate(chain):
        target = load_rule(deg_rule, pts)[:, :2]
        if k > 0:
            ta = np.arccos(-target)
            ca = np.arccos(-current)
            cost = np.hypot(ta[:, None, 0] - ca[None, :, 0], ta[:, None, 1] - ca[None, :, 1])
            r, c = linear_sum_assignment(cost)
            h = math.pi / (deg_rule + 2)
            dist = cost[r, c] / h
            current = current[c]
            info = f"matching distance to the atlas rule {dist.mean():.2f} h mean, {dist.max():.2f} h max"
        else:
            info = "start rule"
        best = 0
        res_best = 0.0
        miss = 0
        for deg in range(1, 2 * deg_rule + 2):
            res, w = fit(current, deg)
            if res < args.tol:
                best, res_best = deg, res
                miss = 0
            else:
                miss += 1
                if miss >= 3:
                    break
        res_next, _ = fit(current, best + 1)
        print(f"atlas rule {deg_rule}/{pts}: {len(current)} nodes, degree reached {best} "
              f"(residual at {best + 1}: {res_next:.1e}); {info}", flush=True)
        _, w = fit(current, max(best, 1))
        result.append({"atlas_degree": deg_rule, "N": len(current), "degree": best,
                       "residual_next": float(res_next), "nodes": np.column_stack([current, w]).tolist()})
    if args.out:
        json.dump(result, open(args.out, "w"))


if __name__ == "__main__":
    main()
