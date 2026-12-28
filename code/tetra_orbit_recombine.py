#!/usr/bin/env python3
"""Replace a large tetrahedral S4 orbit by several smaller strata.

Fully symmetric rules may run out of free parameters during ordinary orbit
demotion. Exchanging a 24-node generic orbit for 12+4+4 nodes reduces the count
by four but increases its unknown count from four to seven. Initialize each
new orbit by projecting barycentric coordinates onto the nearest admissible
stratum, conserve mass, and use the analytic invariant Dubiner LM solver.

Example: python code/tetra_orbit_recombine.py 22 start.json --out run
"""
import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from rule_io import unpack_rule
import sym_elim as se
import tetra_orbit_chain as tc
from tetra_s4_elim_chain import is_pi


def recombinations(orbits, barycentric, orbit_types):
    """Enumerate possible replacements, prioritizing the smallest projection."""
    cases = []
    has_center = any(orbit.size == 1 for orbit, _, _ in orbits)
    for i, (orbit, _, weight) in enumerate(orbits):
        if orbit.size == 12:
            patterns = [(6, 4), (4, 4)]
            if not has_center:
                patterns += [(6, 4, 1), (4, 4, 1)]
        elif orbit.size == 24:
            patterns = [(12, 6, 4), (12, 4, 4), (12, 6, 1),
                        (12, 4, 4, 1), (12, 6, 4, 1)]
            if has_center:
                patterns = [pattern for pattern in patterns if 1 not in pattern]
        else:
            continue
        for pattern in patterns:
            picks = []
            for size in pattern:
                choices = []
                for partition, candidate in orbit_types.items():
                    if candidate.size != size:
                        continue
                    q = tc.project_bary_to_partition(barycentric[i], partition)
                    distance = np.linalg.norm(q - barycentric[i])
                    choices.append((distance, q, partition, candidate))
                choices.sort(key=lambda item: item[0])
                # Distinct repeated-value multisets represent different orbits.
                # If two desired orbits project to the same point set, use the
                # next nearest projection for the second one (if available).
                pick = choices[0]
                seen = [set(np.round(item[1], 12)) for item in picks]
                if set(np.round(pick[1], 12)) in seen:
                    for alternative in choices[1:]:
                        if set(np.round(alternative[1], 12)) not in seen:
                            pick = alternative
                            break
                picks.append(pick)
            score = sum(dist for dist, _, _, _ in picks) / len(picks)
            score *= np.sqrt(weight)
            cases.append((score, i, pattern, picks))
    return sorted(cases, key=lambda case: case[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("start", type=Path)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if args.start.suffix == ".npy":
        array = np.load(args.start)
        rule = {"nodes": array[:, :3], "weights": array[:, 3]}
    else:
        raw = json.loads(args.start.read_text())
        rule = unpack_rule(raw)
    group = se.make_group(se.GENS["s4"])
    orbits = se.decompose(group, np.asarray(rule["nodes"]), np.asarray(rule["weights"]))
    basis = tc.AnalyticTetraBasis(args.degree)
    blocks, dimension = tc.build_invariant_blocks(group, basis, args.seed)
    problem = tc.FastOrbitProblem(basis, blocks, dimension)
    orbit_types, _ = tc.super_orbit_types(group)
    x = problem.setup(orbits)
    points, _ = problem.points(x)
    barycentric = se.bary(points)
    original_count = len(rule["weights"])
    print("start", args.degree, original_count, dimension, len(x),
          np.linalg.norm(problem.res(x)), flush=True)
    # Verify that the starting rule is exact at the requested degree.
    _, cost = tc.solve_lm_scaled(problem, x, 10)
    if cost >= 1e-24:
        raise ValueError(f"source is not exact at degree {args.degree}: cost={cost}")
    command = shlex.join(["python", "code/tetra_orbit_recombine.py", *sys.argv[1:]])
    best = np.inf
    for attempt, (_, i, pattern, picks) in enumerate(
            recombinations(orbits, barycentric, orbit_types), 1):
        if time.monotonic() - started > args.seconds:
            break
        orbit, _, weight = orbits[i]
        for scale in [1.0, 1.15, 0.85]:
            new = list(orbits[:i]) + list(orbits[i + 1:])
            count = sum(pattern)
            for _, bary, _, candidate in picks:
                # Radial displacement in the barycentric simplex, keeping
                # equal entries equal and retaining an interior start.
                adjusted = np.clip(0.25 + (bary - 0.25) * scale, 1e-5, 1.0)
                adjusted /= adjusted.sum()
                q = tc.point_to_duffy(candidate, adjusted[1:])
                new.append((candidate, q, orbit.size * weight / count))
            start = problem.setup(new)
            solution, cost = tc.solve_lm_scaled(problem, start, 170,
                                                stag_win=15, stag_gain=0.01)
            best = min(best, cost)
            print("trial", attempt, "orbit", i, "old", orbit.size, "new", pattern,
                  "scale", scale, "N", int(problem.size.sum()), "cost", cost,
                  "best", best, "sec", round(time.monotonic() - started, 1),
                  flush=True)
            if cost < 1e-24:
                points, weights = se.expand(group, problem, solution)
                separation = cKDTree(points).query(points, k=2)[0][:, 1].min()
                if (separation > 1e-7 and len(weights) < original_count and
                        is_pi(args.degree, points, weights)):
                    path = args.out / f"q{args.degree}_n{len(weights)}_a{attempt}.npy"
                    np.save(path, np.column_stack((points, weights)))
                    metadata = dict(script="code/tetra_orbit_recombine.py",
                                    command=command, seed=args.seed, source=str(args.start),
                                    attempt=attempt, scale=scale,
                                    residual=float(np.sqrt(2 * cost)),
                                    separation=float(separation))
                    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
                    print("solution found:", path, flush=True)
                    return
            if time.monotonic() - started > args.seconds:
                break


if __name__ == "__main__":
    main()
