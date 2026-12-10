"""Merge nearby C4 orbits in Chebyshev angle coordinates and refit the moments."""
import argparse
import json
from rule_io import unpack_rule, dumps_rule
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.spatial.distance import pdist

import square_cheb_c4 as sq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--degree", type=int)
    parser.add_argument("--remove", type=int, default=1)
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()
    rule = unpack_rule(json.loads(args.source.read_text()))
    points = np.asarray(rule["nodes"])
    weights = np.asarray(rule["weights"])
    origin = np.max(abs(points), axis=1) < 1e-12
    centre_weight = float(weights[origin].sum())
    centre = bool(origin.any())
    quadrant = (points[:, 0] > 1e-12) & (points[:, 1] >= -1e-12)
    points, weights = points[quadrant], weights[quadrant]
    if 4 * len(points) + int(centre) != rule["points"]:
        parser.error("Expected a C4 rule with one representative per orbit")
    if not 1 <= args.remove <= len(points) // 2 or args.trials < 1:
        parser.error("Expected a feasible positive pair count and a positive trial count")

    degree = args.degree or rule["degree"]
    basis = sq.SquareC4Basis(degree)
    pairs = np.column_stack(np.triu_indices(len(points), 1))
    order = np.argsort(pdist(np.arcsin(points)))
    for trial in range(min(args.trials, len(order))):
        positions, masses = points.copy(), weights.copy()
        used, drop = set(), []
        for i, j in pairs[order[trial:]]:
            if i in used or j in used:
                continue
            positions[i] = (masses[i] * positions[i] + masses[j] * positions[j]) / (masses[i] + masses[j])
            masses[i] += masses[j]
            used.update((i, j))
            drop.append(j)
            if len(drop) == args.remove:
                break
        if len(drop) != args.remove:
            continue
        positions = np.delete(positions, drop, axis=0)
        masses = np.delete(masses, drop)
        _, residual, _, x, y, w, wc = sq.solve_c4_lm(
            basis, *positions.T, masses, centre, centre_weight, 240, 35, .01)
        nodes, weights_out = sq.expand_c4(x, y, w, centre, wc)
        if not (residual < 1e-12 and weights_out.min() > 0 and np.abs(nodes).max() < 1):
            continue
        count = len(nodes)
        rule.update(id=f"CA-C2-{degree}-{count}-PI-MPC", degree=degree, points=count,
                    nodes=nodes.tolist(), weights=weights_out.tolist(), status="candidate",
                    author="OpenAI Codex", method=__doc__,
                    residual_reported=sq.monomial_residual(degree, nodes, weights_out),
                    reproduce=dict(script="code/square_merge_c4.py", seed=0,
                                   command=shlex.join(["python", "code/square_merge_c4.py", *sys.argv[1:]])))
        args.out.write_text(dumps_rule(rule).rstrip("\n") + "\n")
        return
    raise SystemExit("No PI solution found")


if __name__ == "__main__":
    main()
