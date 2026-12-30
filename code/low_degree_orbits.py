"""Reduce octahedral rules by whole orbits and specialize constant densities."""
import argparse
from itertools import combinations
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.spatial.distance import pdist

import ball_symmetric_search as ball
import sphere_orbit_search as sphere
from build_atlas import moment_residual, SYM
from rule_io import load_rule, write_rule


def sphere_subset(degree, x, w):
    """Drop orbits in batches. Collapse b or c onto axes, diagonals or edge centers."""
    source = sphere.orbits_of_rule(x, w)
    pool = ["a1", "a2", "a3", "b", "c"]
    if len(source) < len(pool):
        raise ValueError("Expected the large degree-25 sphere start")
    sizes = dict(a1=6, a2=12, a3=8, b=24, c=24)
    subsets = [s for k in range(1, len(pool)+1) for s in combinations(pool, k)]
    for kinds in sorted(subsets, key=lambda s: sum(sizes[k] for k in s)):
        problem = sphere.Problem(degree, kinds)
        if problem.unknowns < len(problem.ex):
            continue
        start = problem.start()
        for angle in (0.32, 1.21):
            if "b" in kinds:
                start[len(kinds)] = angle
            fit = problem.solve(start)
            nodes, weights = problem.nodes(fit.x)
            if weights.min() <= 0 or pdist(nodes).min() < 1e-6:
                continue
            if moment_residual("sphere", degree, nodes, weights) < 1e-13:
                return nodes, weights
    raise ValueError("No feasible orbit subset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rule = load_rule(args.source)
    dom = rule["domain"]
    n = args.degree
    if dom not in ("ball", "sphere") or not 1 <= n <= rule["degree"]:
        parser.error("Expected a sphere or ball start of sufficient degree")
    x = np.asarray(rule["nodes"])
    w = np.asarray(rule["weights"])
    if rule["family"] == "equal_weights":
        if dom != "sphere":
            parser.error("only the sphere has a constant theoretical density")
        # The theoretical density is constant on the sphere.
        family = "theoretical_weights"
        tag = "TW"
        method = "Constant density W/N on the same equal-weight design."
        if np.ptp(w) > 1e-14 * w.max():
            raise ValueError("Unequal weights")
    # Historical SYM inputs remain valid warm starts, but only MSYM is emitted.
    elif rule["family"] in ("fully_symmetric", "minimal_fully_symmetric"):
        family = "minimal_fully_symmetric"
        tag = "MSYM"
        method = "Octahedral orbit deletion and specialization with invariant moment refitting."
        if dom == "sphere":
            x, w = sphere_subset(n, x, w)
        else:
            x, w = ball.expand(ball.polish(n, ball.orbits_of(x, w)))
    else:
        parser.error("Expected a fully symmetric or equal-weight start")
    if w.min() <= 0 or moment_residual(dom, n, x, w) > 1e-13:
        raise ValueError("Invalid reduced rule")
    rid = f"CA-{SYM[dom]}-{n:02d}-{len(w)}-PI-{tag}"
    replay = rule["reproduce"]
    replay["command"] += " && OPENBLAS_NUM_THREADS=1 python " + shlex.join(sys.argv)
    replay["script"] = "code/low_degree_orbits.py"
    rule.update(id=rid, degree=n, points=len(w), family=family, nodes=x.tolist(), weights=w.tolist(),
                method=f"{method} Start {rule['id']}. " + rule["method"],
                author="OpenAI Codex (AI-assisted)", status="proposed")
    rule.pop("residual_reported", None)
    rule.pop("certificate", None)
    folder = args.out / family / dom
    folder.mkdir(parents=True, exist_ok=True)
    write_rule(folder / (rid + ".json"), rule)
    print(rid)


if __name__ == "__main__":
    main()
