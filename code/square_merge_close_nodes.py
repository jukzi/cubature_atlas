"""Coalesce nearby weighted square cubature nodes at their mass-weighted centroid."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from rule_io import load_rule, write_rule
from square_elim import monomial_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--tol", type=float, default=5e-7)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    src = load_rule(args.source)
    if src["domain"] != "square" or src["quality"] != "PI" or src["symmetry"] != "full":
        parser.error("Expected a fully symmetric PI square rule")
    if not np.isfinite(args.tol) or args.tol <= 0.0:
        parser.error("--tol must be positive and finite")

    points = np.asarray(src["nodes"])
    weights = np.asarray(src["weights"])
    parent = np.arange(len(points))

    def root(index):
        while parent[index] != index:
            index = parent[index]
        return index

    # Use connected components of the near-neighbour graph, then conserve mass
    # and first moments exactly up to floating-point rounding in each component.
    for i, j in cKDTree(points).query_pairs(args.tol):
        parent[root(j)] = root(i)
    groups = {}
    for i in range(len(points)):
        groups.setdefault(root(i), []).append(i)
    merged_points = []
    merged_weights = []
    for group in groups.values():
        mass = float(weights[group].sum())
        centroid = np.average(points[group], axis=0, weights=weights[group])
        if np.max(np.linalg.norm(points[group] - centroid, axis=1)) > args.tol:
            raise ValueError("A transitive merge component exceeds the tolerance")
        merged_points.append(centroid)
        merged_weights.append(mass)

    nodes = np.array(merged_points)
    weights = np.array(merged_weights)
    degree = src["degree"]
    count = len(weights)
    error = monomial_error(degree, nodes, weights)
    rid = f"CA-C2-{degree:02d}-{count}-PI-MSYM"
    print("merged", len(points), "->", count, "residual", error, flush=True)
    if count >= len(points) or error > 1e-12 or weights.min() <= 0 or np.abs(nodes).max() >= 1:
        raise ValueError("No acceptable merged PI start")

    old = src.get("reproduce", {})
    command = (
        f"python code/square_merge_close_nodes.py rules/{src['family']}/square/{src['id']}.json "
        f"--tol {args.tol} --out results/{rid}.json"
    )
    if old.get("command"):
        command = old["command"] + " && " + command
    rule = dict(
        id=rid,
        domain="square",
        family="minimal_fully_symmetric",
        degree=degree,
        points=count,
        dimension=2,
        quality="PI",
        symmetry="full",
        origin="found",
        status="proposed",
        author="ChatGPT (OpenAI), commissioned and directed by Joerg Kubitz",
        method=f"Merge nearly coincident nodes from {src['id']} at their weighted centroids; {src['method']}",
        reproduce=dict(script="code/square_merge_close_nodes.py", seed=old.get("seed", 0), command=command),
        residual_reported=error,
        nodes=nodes.tolist(),
        weights=weights.tolist(),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_rule(args.out, rule)


if __name__ == "__main__":
    main()
