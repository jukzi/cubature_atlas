#!/usr/bin/env python3
"""Trust-region bounded refit for tetrahedral symmetry-orbit exchanges.

The projected LM solver may stop before a valid rule has been reached when
bounds are active. This variant solves the same invariant Dubiner residual
with SciPy's trust-region reflective least-squares method and the analytic
Jacobian from tetra_orbit_chain.py. It then uses the existing scaled LM for a
final polish if close to convergence. No test or tolerance is relaxed.

Default: replace a four-node triplet orbit by the centroid, testing innermost
orbits first. With --moves six, test 6->4+center exchanges; with --moves split
test the larger-orbit recombinations of tetra_orbit_recombine.py.
"""
import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from rule_io import unpack_rule
import sym_elim as se
import tetra_orbit_chain as tc
import tetra_orbit_exchange as ex
import tetra_orbit_recombine as rec
from tetra_s4_elim_chain import is_pi


def trf_refit(problem, start, max_nfev):
    lo, hi = problem.bounds()
    lo = np.maximum(lo, 1e-10)
    hi[:problem.off[-1]] = 1 - 1e-10
    start = np.clip(start, lo * 1.01, hi * 0.9999999)
    fit = least_squares(problem.res, start, jac=problem.jac,
                        bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev,
                        tr_solver="exact", ftol=1e-13, gtol=1e-13, xtol=1e-13)
    solution, cost = fit.x, fit.cost
    if cost < 1e-10:
        solution, cost = tc.solve_lm_scaled(problem, solution, 300,
                                            stag_win=0, margin=1e-9)
    return solution, cost


def trials(orbits, points, types, moves, attempts):
    """Reuse the ordinary trial indices to preserve reproducibility."""
    orbit4 = types[((0,), (1, 2, 3))]
    center = types[((0, 1, 2, 3),)]
    count = sum(orbit.size for orbit, _, _ in orbits)
    if moves != "split":
        data = list(enumerate(ex.exchange_trials(orbits, points), 1))
        if moves == "center":
            data.sort(key=lambda item: (item[1][1] != "center4",
                       np.linalg.norm(se.bary(points[item[1][0]:item[1][0] + 1])[0] - 0.25)))
            key = "center4"
        else:
            data.sort(key=lambda item: (item[1][1] != "six_to_five",
                       -orbits[item[1][0]][2]))
            key = "six_to_five"
        for attempt, trial in data:
            if trial[1] != key or (attempts and attempt not in attempts):
                continue
            new = ex.exchanged_orbits(orbits, orbit4, center, trial, count)
            yield attempt, trial[1], 1.0, new
    else:
        data = list(enumerate(rec.recombinations(orbits, se.bary(points), types), 1))
        if attempts:
            order = {a: i for i, a in enumerate(attempts)}
            data = [item for item in data if item[0] in order]
            data.sort(key=lambda item: order[item[0]])
        for attempt, (_, i, pattern, picks) in data:
            orbit, _, weight = orbits[i]
            for scale in [1.0, 0.85, 1.15]:
                new = list(orbits[:i]) + list(orbits[i + 1:])
                for _, bary, _, candidate in picks:
                    adjusted = np.clip(0.25 + (bary - 0.25) * scale, 1e-5, 1.0)
                    adjusted /= adjusted.sum()
                    q = tc.point_to_duffy(candidate, adjusted[1:])
                    new.append((candidate, q, orbit.size * weight / sum(pattern)))
                yield attempt, "split", scale, new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("start", type=Path)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--max-nfev", type=int, default=170)
    parser.add_argument("--moves", choices=["center", "six", "split"], default="center")
    parser.add_argument("--attempts", type=int, nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if args.start.suffix == ".npy":
        data = np.load(args.start)
        rule = {"nodes": data[:, :3], "weights": data[:, 3]}
    else:
        rule = unpack_rule(json.loads(args.start.read_text()))
    group = se.make_group(se.GENS["s4"])
    orbits = se.decompose(group, np.asarray(rule["nodes"]), np.asarray(rule["weights"]))
    basis = tc.AnalyticTetraBasis(args.degree)
    blocks, dimension = tc.build_invariant_blocks(group, basis, args.seed)
    problem = tc.FastOrbitProblem(basis, blocks, dimension)
    types, _ = tc.super_orbit_types(group)
    x = problem.setup(orbits)
    original_points, _ = problem.points(x)
    count = len(rule["weights"])
    print("start", args.degree, count, dimension, len(x),
          np.linalg.norm(problem.res(x)), flush=True)
    _, cost = tc.solve_lm_scaled(problem, x, 10)
    if cost >= 1e-24:
        raise ValueError(f"source is not exact at degree {args.degree}: cost={cost}")
    command = shlex.join(["python", "code/tetra_orbit_center_trf.py", *sys.argv[1:]])
    for attempt, mode, scale, new in trials(
            orbits, original_points, types, args.moves, args.attempts):
        if time.monotonic() - started > args.seconds:
            break
        start = problem.setup(new)
        solution, cost = trf_refit(problem, start, args.max_nfev)
        print("trial", attempt, mode, scale, "N", int(problem.size.sum()), "cost", cost,
              "sec", round(time.monotonic() - started, 1), flush=True)
        if cost >= 1e-24:
            continue
        points, weights = se.expand(group, problem, solution)
        separation = cKDTree(points).query(points, k=2)[0][:, 1].min()
        if len(weights) >= count or separation <= 1e-7:
            continue
        if not is_pi(args.degree, points, weights):
            continue
        path = args.out / f"q{args.degree}_n{len(weights)}_a{attempt}.npy"
        np.save(path, np.column_stack((points, weights)))
        metadata = dict(script="code/tetra_orbit_center_trf.py", seed=args.seed,
                        command=command, mode=mode, attempt=attempt, scale=scale,
                        residual=float(np.sqrt(2 * cost)), source=str(args.start),
                        separation=float(separation))
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print("solution found:", path, flush=True)
        return


if __name__ == "__main__":
    main()
