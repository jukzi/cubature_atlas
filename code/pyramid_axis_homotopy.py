"""Reduce a D4 pyramid quadrature rule by continuing one axis weight to zero.

Unlike a large single deletion step, gradually fix the selected weight at
smaller positive values and solve the remaining orthogonal moment equations.
Try each axis point; optional null-space walks diversify the exact starts.
Save only a positive, strictly interior, separated numerical rule.
"""

import argparse
from pathlib import Path
import shlex
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.linalg import null_space
from scipy.spatial import cKDTree

import pyramid_elim as pe


class FixedWeight(pe.Solver):
    """Moment solve with one fixed orbit weight, not a weighted penalty."""

    def __init__(self, degree, orbit):
        super().__init__(degree, "C4v", 1e-8)
        self.orbit = orbit

    def system(self, rule):
        residual, jacobian, orbits, coordinates = super().system(rule)
        mask = ~((orbits == self.orbit) & (coordinates == 3))
        return residual, jacobian[:, mask], orbits[mask], coordinates[mask]


def sweep(rule, orbit, degree, steps):
    """Follow exact fits while lowering the fixed weight to zero."""
    solver = FixedWeight(degree, orbit)
    current = rule.copy()
    initial_weight = current.w[orbit]
    fraction = 1.0
    delta = 0.125
    stage = 0
    while delta >= 1e-5 and stage < 200:
        next_fraction = max(0.0, fraction - delta)
        trial = current.copy()
        trial.w[orbit] = max(initial_weight * next_fraction, 1e-16)
        trial, residual = solver.solve(trial, steps, tol=5e-14, stall=18)
        stage += 1
        if residual < 2e-13:
            current = trial
            fraction = next_fraction
            delta = min(0.3, delta * 1.6)
            if fraction == 0.0:
                return trial.drop(orbit), fraction
        else:
            delta *= 0.5
    return None, fraction


def walk(solver, rule, rng, scale):
    """An exact-fit null-space random restart, respecting positivity/bounds."""
    _, jacobian, orbits, coordinates = solver.system(rule)
    scaling = solver.scale(rule, orbits, coordinates)
    directions = null_space(jacobian * scaling, rcond=1e-11)
    if directions.size == 0:
        return rule
    step = directions @ rng.normal(size=directions.shape[1]) * scale
    trial, _ = solver.apply(rule, orbits, coordinates, step, scaling)
    trial, residual = solver.solve(trial, 100, tol=5e-14, stall=15)
    return trial if residual < 2e-13 else rule


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="D4 PI pyramid rule of at least the requested degree")
    parser.add_argument("--degree", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--time", type=float, default=240)
    args = parser.parse_args(argv)
    start = pe.load_rule(args.source)
    args.degree = args.degree or start["degree"]
    if start["domain"] != "pyramid" or start["quality"] != "PI" or start["degree"] < args.degree:
        parser.error("a PI pyramid source of at least the requested degree is required")
    if min(args.degree, args.repeats, args.steps, args.time) <= 0:
        parser.error("positive degree, repeats, steps and time required")
    rule = pe.from_nodes([list(x) + [w] for x, w in zip(start["nodes"], start["weights"])],
                         "C4v")
    solver = pe.Solver(args.degree, "C4v", 1e-8)
    if np.max(np.abs(solver.residual(rule))) > 2e-13:
        parser.error("source does not satisfy the requested moments")
    rng = np.random.default_rng(args.seed)
    started = time.monotonic()
    center = [i for i, t in enumerate(rule.typ) if t == "C"]
    center.sort(key=lambda i: rule.w[i])
    current = rule
    best_fraction = 1.0
    for repeat in range(args.repeats):
        if repeat:
            current = walk(solver, current, rng, 0.3 + 0.15 * repeat)
        for i in center:
            if time.monotonic() - started > args.time:
                print("best remaining weight fraction", best_fraction, flush=True)
                return
            candidate, fraction = sweep(current, i, args.degree, args.steps)
            print("orbit", i, "repeat", repeat, "remaining weight fraction", fraction,
                  "time", time.monotonic() - started, flush=True)
            best_fraction = min(best_fraction, fraction)
            if candidate is None:
                continue
            candidate, residual = solver.solve(candidate, 200, tol=3e-14, stall=30)
            points = np.asarray(candidate.nodes())[:, :3]
            gap = cKDTree(points).query(points, k=2)[0][:, 1].min()
            if residual > 2e-13 or gap < 1e-5 or candidate.w.min() < 1e-10:
                print("reject", residual, gap, candidate.w.min(), flush=True)
                continue
            options = SimpleNamespace(degree=args.degree, group="C4v", seed=args.seed)
            command = "python code/pyramid_axis_homotopy.py " + shlex.join(
                argv if argv is not None else sys.argv[1:])
            out = pe.make_rule(candidate, options, command, start)
            if out["symmetry"] != "full":
                raise ValueError("the candidate lost full symmetry")
            out["author"] = "OpenAI (AI-assisted)"
            out["method"] = (
                f"D4 axis-weight continuation to zero, with null-space walks and analytic "
                f"orthogonal moment refit from {start['id']}. {start.get('method', '')}"
            )
            previous = start.get("reproduce", {})
            seeds = previous.get("seed")
            if seeds is not None:
                seeds = seeds if isinstance(seeds, list) else [seeds]
                seeds = seeds + [args.seed]
            else:
                seeds = args.seed
            out["reproduce"] = dict(
                script="code/pyramid_axis_homotopy.py", seed=seeds,
                command=" && ".join(c for c in (previous.get("command"), command) if c),
            )
            for field in ("source", "reference"):
                if field in start:
                    out[field] = start[field]
            path = args.out / (out["id"] + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            pe.write_rule(str(path), out)
            print("ACCEPT", path, residual, gap, flush=True)
            return
    print("best remaining weight fraction", best_fraction, flush=True)


if __name__ == "__main__":
    main()
