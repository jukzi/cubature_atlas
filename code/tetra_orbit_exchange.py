#!/usr/bin/env python3
"""Try complete-orbit replacements on fully symmetric tetrahedron PI rules.

A four-node orbit can be replaced by the centroid. A six-node (two pairs of
equal barycentric coordinates) orbit can be replaced by a four-node triplet
orbit and the centroid. These change the orbit count by a nonmultiple of four
or six and can even increase the number of free parameters while reducing the
node count. Preserve total weight, vary the new orbit radius and the split of
its mass, then refit with the analytic invariant Dubiner and scaled LM solver
from tetra_orbit_chain.py.

Example: python code/tetra_orbit_exchange.py 22 \
    rules/literature/3d/worku_hicken_zingg_2024/tetra/CA-T3-22-616-PI-WHZ.json --out run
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


def exchange_trials(orbits, points):
    """Enumerate deletions, 4->1 swaps and 6->4+1 swaps."""
    trials = []
    has_center = any(orbit.size == 1 for orbit, _, _ in orbits)
    for i, (orbit, _, _) in enumerate(orbits):
        if orbit.size == 4:
            trials.append((i, "delete4", None, None))
            if not has_center:
                trials.append((i, "center4", None, None))
        elif orbit.size == 6 and not has_center:
            vals = np.sort(se.bary(points[i:i + 1])[0])
            b0, b1 = vals[0], vals[-1]
            for a in [b0, b1, 0.25 + (b0 - 0.25) * 0.75,
                      0.25 + (b1 - 0.25) * 0.75,
                      0.25 + (b0 - 0.25) * 0.4,
                      0.25 + (b1 - 0.25) * 0.4]:
                # Triple barycentric value a, singleton 1-3a.
                a = float(np.clip(a, 0.0001, 1 / 3 - 0.0001))
                for fraction in [0.05, 0.25, 0.5]:
                    trials.append((i, "six_to_five", a, fraction))
    # Deterministic ordering: try light pair orbits before the four-node
    # exchanges, then try the light four-node orbits first.
    return sorted(trials, key=lambda trial: (trial[1] != "six_to_five",
                  orbits[trial[0]][2], abs((trial[2] or 0.25) - 0.25),
                  trial[3] or 0))


def exchanged_orbits(orbits, orbit4, center, trial, original_count):
    i, mode, a, fraction = trial
    _, _, weight = orbits[i]
    new = list(orbits[:i]) + list(orbits[i + 1:])
    if mode == "delete4":
        mass = sum(orbit.size * w for orbit, _, w in new)
        new = [(orbit, q, w / (6 * mass)) for orbit, q, w in new]
    elif mode == "center4":
        new.append((center, np.zeros(0), 4 * weight))
    else:
        dq = tc.point_to_duffy(orbit4, np.array([a, a, a]))
        new.extend([(orbit4, dq, 6 * weight * (1 - fraction) / 4),
                    (center, np.zeros(0), 6 * weight * fraction)])
    assert sum(orbit.size for orbit, _, _ in new) < original_count
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("start", type=Path)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--seconds", type=float, default=360)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    raw = json.loads(args.start.read_text())
    rule = unpack_rule(raw)
    group = se.make_group(se.GENS["s4"])
    orbits = se.decompose(group, np.asarray(rule["nodes"]), np.asarray(rule["weights"]))
    basis = tc.AnalyticTetraBasis(args.degree)
    blocks, dimension = tc.build_invariant_blocks(group, basis, args.seed)
    problem = tc.FastOrbitProblem(basis, blocks, dimension)
    types, _ = tc.super_orbit_types(group)
    orbit4 = types[((0,), (1, 2, 3))]
    center = types[((0, 1, 2, 3),)]
    x = problem.setup(orbits)
    original_points, _ = problem.points(x)
    count = len(rule["weights"])
    print("start", args.degree, count, dimension, len(x),
          np.linalg.norm(problem.res(x)), flush=True)
    # Calibrate the residual and LM on the original exact source.
    _, cost = tc.solve_lm_scaled(problem, x, 10)
    if cost >= 1e-24:
        raise ValueError(f"source is not exact at degree {args.degree}: cost={cost}")
    command = shlex.join(["python", "code/tetra_orbit_exchange.py", *sys.argv[1:]])
    best = np.inf
    for attempt, trial in enumerate(exchange_trials(orbits, original_points), 1):
        if time.monotonic() - started > args.seconds:
            break
        new = exchanged_orbits(orbits, orbit4, center, trial, count)
        start = problem.setup(new)
        solution, cost = tc.solve_lm_scaled(problem, start, args.iterations,
                                            stag_win=22, stag_gain=0.005)
        best = min(best, cost)
        print("trial", attempt, *trial, "N", int(problem.size.sum()),
              "cost", cost, "best", best,
              "sec", round(time.monotonic() - started, 1), flush=True)
        if cost >= 1e-24:
            continue
        points, weights = se.expand(group, problem, solution)
        separation = cKDTree(points).query(points, k=2)[0][:, 1].min()
        if len(weights) >= count or separation < 1e-7:
            continue
        if not is_pi(args.degree, points, weights):
            continue
        path = args.out / f"q{args.degree}_n{len(weights)}_a{attempt}.npy"
        np.save(path, np.column_stack((points, weights)))
        metadata = dict(script="code/tetra_orbit_exchange.py", seed=args.seed,
                        command=command, mode=trial[1], attempt=attempt,
                        residual=float(np.sqrt(2 * cost)), source=str(args.start),
                        separation=float(separation))
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print("solution found:", path, flush=True)


if __name__ == "__main__":
    main()
