"""Warm deletion of complete regular polyhedral shells and radial-gap refit."""
import argparse
from pathlib import Path
import shlex
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist, cdist

from gaussian_equal_polyhedral_shells import DOMAIN, SIZES, record, setup, shells
from gaussian_search import validated, write_rule
from rule_io import load_rule

SCRIPT = "code/gaussian_equal_polyhedral_reduce.py"


def unpack(rule):
    """Recover shell types and sorted radii from a polyhedral source rule."""
    x = np.array(rule["nodes"])
    rad = np.linalg.norm(x, axis=1)
    order = np.argsort(rad)
    groups = np.split(order, np.where(np.diff(rad[order]) > 1e-8)[0] + 1)
    types = []
    radii = []
    for group in groups:
        if len(group) not in SIZES:
            raise ValueError("source is not a collection of separate polyhedral shells")
        kind = SIZES.index(len(group))
        radius = rad[group].mean()
        if radius <= 0 or np.max(cdist(x[group] / radius, shells()[kind]).min(axis=1)) > 1e-7:
            raise ValueError("source angular orbits must use the canonical polyhedra")
        types.append(kind)
        radii.append(radius)
    types = np.array(types)
    radii = np.array(radii)
    order = np.lexsort((radii, types))
    return types[order], radii[order]


def fit(types, rad, degree, deadline, gap):
    angular, powers, moments = setup(degree)
    sizes = np.array([len(angular[i]) for i in types])
    count = int(sizes.sum())
    matrix = moments[:, types] * sizes[None, :] / count
    # Each polyhedral orbit type has cumulative positive radial gaps.
    # This keeps repeats of the same orbit away from coincidence.
    transform = np.tril(np.ones((len(types), len(types)))) * (types[:, None] == types[None, :])
    gaps = np.linalg.solve(transform, rad)

    def moments_at(z, jac=False):
        if time.monotonic() > deadline:
            raise TimeoutError
        radius = transform @ z
        if not jac:
            return (matrix * (radius * radius)[None, :] ** powers[:, None]).sum(axis=1) - 1
        derivatives = matrix * 2 * powers[:, None] * radius[None, :] ** (2 * powers[:, None] - 1)
        return derivatives @ transform

    try:
        result = least_squares(
            moments_at, np.maximum(gaps, gap * 1.001),
            jac=lambda z: moments_at(z, True), bounds=(gap, np.inf),
            max_nfev=500, gtol=1e-14, ftol=1e-14, xtol=1e-14,
        )
    except (TimeoutError, ValueError, np.linalg.LinAlgError):
        return None, np.inf
    error = np.max(abs(result.fun))
    rad = transform @ result.x
    if error > 1e-12:
        return None, error
    x = np.vstack([angular[j] * radius for j, radius in zip(types, rad)])
    weights = np.full(count, 1 / count)
    if pdist(x).min() < gap * .99:
        return None, error
    if validated(DOMAIN, degree, x, weights, "PI", "equal_weights") is None:
        return None, error
    return (x, rad), error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gap", type=float, default=.02)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds <= 0 or args.gap <= 0:
        parser.error("positive time and radial gap required")
    source = load_rule(args.source)
    if source.get("domain") != DOMAIN or source.get("family") != "equal_weights":
        parser.error("source must be an E3 Gaussian equal-weight rule")
    degree = source["degree"]
    types, rad = unpack(source)
    deadline = time.monotonic() + args.seconds
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    previous = source.get("reproduce", {})
    prefix = previous.get("command")
    command = shlex.join([
        "python", SCRIPT, "--source", "results/" + args.source.name,
        "--seed", str(args.seed), "--seconds", str(args.seconds), "--gap",
        str(args.gap), "--out", "results",
    ])
    if prefix:
        command = prefix + " && " + command
    seed = previous.get("seed")
    seeds = seed if isinstance(seed, list) else ([] if seed is None else [seed])
    seeds = [*seeds, args.seed]
    cap = source["points"] + 1
    while time.monotonic() < deadline:
        found = False
        for i in [-1, *rng.permutation(len(types))]:
            if time.monotonic() > deadline:
                break
            if i < 0:
                trial_types, trial_rad = types, rad
            else:
                trial_types = np.delete(types, i)
                trial_rad = np.delete(rad, i)
            if not len(trial_types):
                continue
            count = sum(SIZES[j] for j in trial_types)
            if count >= cap:
                continue
            solution, error = fit(
                trial_types, trial_rad, degree, min(deadline, time.monotonic() + 1.3), args.gap,
            )
            print(count, "remove", i, "res", error, flush=True)
            if solution is None:
                continue
            x, rad = solution
            types = trial_types
            cap = count
            found = True
            method = "Warm complete-shell deletion with explicit minimum radial spacing within each angular orbit type."
            if source.get("method"):
                method += " " + source["method"]
            rule = record(degree, x, method, SCRIPT, seeds, command)
            write_rule(args.out / (rule["id"] + ".json"), rule)
            print("FOUND", rule["id"], "sep", pdist(x).min(), flush=True)
            break
        if not found:
            break


if __name__ == "__main__":
    main()
