"""Coalesce a nearly axial D4 orbit by snapping and summing near-overlapping weights."""

import argparse
from pathlib import Path

import numpy as np

from rule_io import load_rule, write_rule
from square_elim import monomial_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--tol", type=float, default=5e-8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    src = load_rule(args.source)
    if src["domain"] != "square" or src["quality"] != "PI" or src["symmetry"] != "full":
        parser.error("Expected a fully symmetric PI square rule")
    if not np.isfinite(args.tol) or args.tol <= 0.0:
        parser.error("--tol must be positive and finite")

    # Snapping sign-paired points to zero changes only even moments, by O(tol**2).
    points = np.asarray(src["nodes"]).copy()
    points[np.abs(points) < args.tol] = 0.0
    unique = {}
    for point, weight in zip(points, src["weights"], strict=True):
        key = tuple(point)
        unique[key] = unique.get(key, 0.0) + weight
    nodes = np.array(list(unique))
    weights = np.array(list(unique.values()))
    degree = src["degree"]
    count = len(weights)
    error = monomial_error(degree, nodes, weights)
    rid = f"CA-C2-{degree:02d}-{count}-PI-MSYM"
    print("snapped", len(points), "->", count, "residual", error, flush=True)
    if count >= len(points) or error > 1e-12 or weights.min() <= 0 or np.abs(nodes).max() >= 1:
        raise ValueError("No acceptable snapped PI start")

    old = src.get("reproduce", {})
    command = (
        f"python code/square_snap_near_axis.py rules/{src['family']}/square/{src['id']}.json "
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
        method=(
            f"Merge nearly coincident axis-orbit nodes from {src['id']} "
            f"by snapping to axis and summing weights; {src['method']}"
        ),
        reproduce=dict(script="code/square_snap_near_axis.py", seed=old.get("seed", 0), command=command),
        residual_reported=error,
        nodes=nodes.tolist(),
        weights=weights.tolist(),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_rule(args.out, rule)


if __name__ == "__main__":
    main()
