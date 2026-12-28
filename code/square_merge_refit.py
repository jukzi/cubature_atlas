"""Coalesce nearby weighted D4 square nodes, then refit with the atlas moment solver."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import cubature_generic as cg
import minimal_sym_elim as me
from rule_io import load_rule, write_rule


def merge(nodes, weights, tolerance):
    """Conserve mass and first moments in every near-neighbor component."""
    parent = np.arange(len(nodes))

    def root(index):
        while parent[index] != index:
            index = parent[index]
        return index

    for i, j in cKDTree(nodes).query_pairs(tolerance):
        parent[root(j)] = root(i)
    groups = {}
    for i in range(len(nodes)):
        groups.setdefault(root(i), []).append(i)
    x = []
    w = []
    for group in groups.values():
        mass = float(weights[group].sum())
        centroid = np.average(nodes[group], axis=0, weights=weights[group])
        if np.max(np.linalg.norm(nodes[group] - centroid, axis=1)) > tolerance:
            raise ValueError("transitive merge component exceeds tolerance")
        x.append(centroid)
        w.append(mass)
    return np.asarray(x), np.asarray(w)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--tol", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    src = load_rule(args.source)
    if src["domain"] != "square" or src["quality"] != "PI" or src["symmetry"] != "full":
        parser.error("Expected fully symmetric PI square input")
    if not np.isfinite(args.tol) or args.tol <= 0.0:
        parser.error("positive finite tolerance required")

    nodes = np.asarray(src["nodes"])
    weights = np.asarray(src["weights"])
    x, w = merge(nodes, weights, args.tol)
    print("merged", len(nodes), "->", len(x), flush=True)
    if len(x) >= len(nodes) or w.min() <= 0.0 or np.abs(x).max() >= 1.0:
        raise ValueError("no valid coalesced start")

    degree = src["degree"]
    group, basis = me.build_basis_and_group("square", degree)
    orbits = me.cluster_weighted_orbits(x, w / 4.0, group, tol=1e-6)
    params = cg.pack_orbit_parameters(orbits)
    residual = float(np.linalg.norm(cg.evaluate_moment_residual(basis, orbits, params)))
    print("pre-refit residual", residual, flush=True)

    # These are start values, not submitted candidates. Refit the entire stock
    # invariant moment system and let its unchanged validator decide acceptance.
    residual, params = cg.polish_minimum_norm_gauss_newton(
        basis, orbits, params, max_steps=12, require_interior=True
    )
    if residual > 1e-12:
        ok, residual, _, params = me.solve_candidate_orbits(
            basis, orbits, params, degree, max_steps=60, pull_margin=1e-6
        )
        if not ok:
            raise ValueError("stock moment refit failed")
    valid, _, _, metrics = me.cleanup_and_verify("square", degree, basis, group, orbits, params, 1e-6)
    if not valid or metrics["points"] >= src["points"]:
        raise ValueError("stock family check rejected refit")
    n = metrics["points"]
    rid = f"CA-C2-{degree:02d}-{n}-PI-MSYM"
    command = (
        f"python code/square_merge_refit.py rules/atlas/sym/PI/square/{src['id']}.json "
        f"--tol {args.tol} --out results/{rid}.json"
    )
    rule = me.build_rule_dict(
        src, "square", degree, "minimal_fully_symmetric", "MSYM",
        "ChatGPT (OpenAI), commissioned and directed by Joerg Kubitz",
        metrics, [("merge-refit", src["points"] - n, src["points"], n)], 0, command,
    )
    rule["method"] = (
        f"Mass-weighted centroid merge of close D4 nodes and stock orthogonal moment refit from "
        f"{src['id']} ({src['points']} -> {n} nodes). {src['method']}"
    )
    rule["reproduce"]["script"] = "code/square_merge_refit.py"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_rule(args.out, rule)
    print("REFIT", rid, "residual", metrics["monom_res"], "margin", metrics["margin"], flush=True)


if __name__ == "__main__":
    main()
