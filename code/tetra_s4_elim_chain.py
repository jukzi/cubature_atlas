#!/usr/bin/env python3
"""Repeated symmetric orbit elimination on the tetrahedron down to a target node count.

Starts from a symmetric PI rule (for example the single-start rule of
code/cubature_generic.py --symmetry full) and removes one orbit after the other
with the machinery of code/tetra_block_elim.py: the orbits are ranked by the
linear null-space prediction (--order linear there), the first orbit whose
removal gives a PI rule (Levenberg-Marquardt on the invariant Dubiner moments,
mass of the removed orbit moved to the nearest orbit) is accepted, and the
search continues from the new rule. It stops at the target node count or when
none of the first --tries ranked orbits can be removed.

Deterministic: the only random numbers are the sample points of the invariant
basis, drawn from the stored --seed. Every accepted rule is written as an atlas
rule JSON (with the command and seed) to --out.

Example:
  python code/tetra_s4_elim_chain.py 17 start.json --group s4 --target 284 --seed 1 --out runs/
"""
import argparse
import json
import shlex
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

import sym_elim as se
import po_elim
import tetra_block_elim as tbe
from rule_io import unpack_rule, dumps_rule


SYMMETRY_NAME = {"s4": "full", "a4": "chiral", "s3": "mirror", "c3": "C3"}


def is_pi(degree, points, weights):
    if np.min(se.bary(points)) < -1e-15:
        return False
    if np.min(weights) <= 0:
        return False
    return po_elim.monomial_error("tetra", degree, points, weights) < 1e-11


def remove_one(prob, group, orbits, degree, tries, iterations, homotopy=0):
    """Try the first `tries` orbits of the linear ranking; return (orbits, x, drop) or None."""
    x = prob.setup(orbits)
    order, scores = tbe.linear_order(prob, x)
    for drop in order[:tries]:
        if not np.isfinite(scores[drop]):
            break
        orbit, _, w = orbits[drop]
        # The trials below call prob.setup with other orbits: set up the full list again.
        points, _ = prob.points(prob.setup(orbits))
        image = np.array([se.apply(g, points[drop:drop + 1])[0] for g in group])
        distances = np.min(np.linalg.norm(points[:, None] - image, axis=2), axis=1)
        distances[drop] = np.inf
        near = int(np.argmin(distances))
        trial = []
        for i, (ob, p, wt) in enumerate(orbits):
            if i == drop:
                continue
            if i == near:
                wt = wt + orbit.size * w / ob.size
            trial.append((ob, p, wt))
        if homotopy > 0:
            result = homotopy_remove(prob, group, orbits, degree, int(drop), homotopy, iterations)
            if result is None:
                continue
            return result[0], result[1], int(drop), orbit.size
        y = prob.setup(trial)
        y, cost = prob.solve_lm(y, iterations)
        if cost >= 1e-24:
            print(f"    orbit {int(drop)} size {orbit.size}: cost {cost:.3g}", flush=True)
            continue
        points, weights = se.expand(group, prob, y)
        if not is_pi(degree, points, weights):
            print(f"    orbit {int(drop)} size {orbit.size}: not PI", flush=True)
            continue
        return points, weights, int(drop), orbit.size
    return None


def homotopy_remove(prob, group, orbits, degree, drop, steps, iterations):
    """Pull the weight of orbit `drop` to zero in `steps` stages, all other unknowns free.

    The weight of the orbit is fixed by equal lower and upper bounds at
    w (1 - s / steps), s = 1 .. steps; every stage is a bounded LM solve of the
    moment equations from the previous stage (nodes stay in the closed
    tetrahedron by the Duffy parametrisation, weights >= 0). Returns the points
    and weights without the orbit, or None.
    """
    x = prob.setup(orbits)
    lo0, hi0 = prob.bounds()
    index = prob.off[-1] + drop
    w0 = x[index]
    original = prob.bounds
    try:
        for stage in range(1, steps + 1):
            target = w0 * (1 - stage / steps)
            lo = lo0.copy()
            hi = hi0.copy()
            lo[index] = target
            hi[index] = target
            prob.bounds = lambda lo=lo, hi=hi: (lo, hi)
            x[index] = target
            x, cost = prob.solve_lm(x, iterations)
            if cost >= 1e-24:
                print(f"    orbit {drop} size {orbits[drop][0].size}: homotopy stage {stage}/{steps} cost {cost:.3g}",
                      flush=True)
                return None
    finally:
        prob.bounds = original
    points, weights = se.expand(group, prob, x)
    keep = weights > 0
    points = points[keep]
    weights = weights[keep]
    if not is_pi(degree, points, weights):
        print(f"    orbit {drop}: homotopy end not PI", flush=True)
        return None
    return points, weights


def write_rule(out_dir, degree, group_name, points, weights, seed, command, start):
    n = len(weights)
    rule_id = f"CA-T3-{degree}-{n}-PI-MPC"
    rule = {
        "id": rule_id,
        "family": "minimal_pointcount_for_degree_n_PI",
        "domain": "tetra",
        "dimension": 3,
        "degree": degree,
        "points": n,
        "quality": "PI",
        "symmetry": SYMMETRY_NAME[group_name],
        "origin": "found",
        "method": ("numerical search of this atlas: repeated symmetric orbit elimination "
                   "(code/tetra_s4_elim_chain.py, linear null-space ranking of code/tetra_block_elim.py) "
                   f"started from {start}"),
        "author": "Claude (Anthropic), commissioned and directed by Joerg Kubitz",
        "reproduce": {"script": "code/tetra_s4_elim_chain.py", "seed": seed, "command": command},
        "status": "numerical",
        "nodes": [list(map(float, p)) + [float(w)] for p, w in zip(points, weights)],
    }
    path = out_dir / f"{rule_id}.json"
    path.write_text(dumps_rule(unpack_rule(rule)))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("degree", type=int)
    parser.add_argument("start", type=Path)
    parser.add_argument("--group", choices=["s4", "a4", "s3", "c3"], default="s4")
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tries", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--homotopy", type=int, default=0,
                        help="pull the weight of the orbit to zero in this many stages instead of dropping it at once")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    command = shlex.join(["python", "code/tetra_s4_elim_chain.py", *sys.argv[1:]])
    started = perf_counter()
    rule = unpack_rule(json.loads(args.start.read_text()))
    group = se.make_group(se.GENS[args.group])
    basis = tbe.TetraBasis("tetra", args.degree)
    prob = tbe.OrbitProblem(basis, tbe.invariant_basis(group, basis, args.seed))
    points = np.asarray(rule["nodes"])
    weights = np.asarray(rule["weights"])
    print(f"start {len(weights)} points, {prob.M} equations", flush=True)
    while len(weights) > args.target:
        orbits = se.decompose(group, points, weights)
        result = remove_one(prob, group, orbits, args.degree, args.tries, args.iterations, args.homotopy)
        if result is None:
            print(f"stuck at {len(weights)} points after {perf_counter() - started:.1f}s", flush=True)
            break
        points, weights, drop, size = result
        path = write_rule(args.out, args.degree, args.group, points, weights, args.seed, command, args.start.name)
        print(f"  -> {len(weights)} points (orbit {drop}, size {size}) {perf_counter() - started:.1f}s {path}",
              flush=True)


if __name__ == "__main__":
    main()
