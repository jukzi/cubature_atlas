"""Concentric regular polyhedral shells for equal-weight E3 Gaussian rules.

The regular icosahedron vertices, normalized face centres (dodecahedron),
and normalized edge centres (icosidodecahedron) each form a spherical
5-design. All have a common icosahedral symmetry group. Fit independent
Cartesian moments of the Gaussian measure by varying the shell radii only.
"""
import argparse
from functools import lru_cache
import itertools
from pathlib import Path
import shlex
import time

import numpy as np
from scipy.linalg import qr
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist, pdist
from scipy.special import poch
from scipy.stats import gamma

from gaussian_search import atlas, validated, write_rule

DOMAIN = "space_gauss"
SIZES = (12, 20, 30)
SCRIPT = "code/gaussian_equal_polyhedral_shells.py"


@lru_cache(maxsize=1)
def shells():
    """Generate the three angular orbits directly from the golden ratio."""
    phi = (1 + np.sqrt(5)) / 2
    x = np.array([
        np.roll([0, a, b * phi], k)
        for a, b in itertools.product((-1., 1.), repeat=2)
        for k in range(3)
    ])
    x /= np.linalg.norm(x, axis=1)[:, None]
    distances = cdist(x, x)
    distances[distances < 1e-10] = np.inf
    edge = distances.min()
    edges = [
        (i, j)
        for i, j in itertools.combinations(range(len(x)), 2)
        if abs(distances[i, j] - edge) < 1e-9
    ]
    faces = [
        (i, j, k)
        for i, j, k in itertools.combinations(range(len(x)), 3)
        if max(
            abs(distances[i, j] - edge), abs(distances[i, k] - edge),
            abs(distances[j, k] - edge)
        ) < 1e-9
    ]
    y = np.array([x[list(face)].mean(axis=0) for face in faces])
    y /= np.linalg.norm(y, axis=1)[:, None]
    z = np.array([x[list(pair)].mean(axis=0) for pair in edges])
    z /= np.linalg.norm(z, axis=1)[:, None]
    if tuple(map(len, (x, y, z))) != SIZES:
        raise ValueError("unexpected polyhedral orbit size")
    return x, y, z


@lru_cache(maxsize=8)
def setup(degree):
    """Select independent nonconstant even moments for the radial fit.

    A row at total even degree 2k is the angular moment multiplied by
    radius^(2k); all odd monomials vanish by coordinate reflections.
    Exact Gaussian moments equal the products of rising factorials
    (1/2)_a, (1/2)_b, (1/2)_c after normalization by the total mass.
    """
    angular = shells()
    exponents = np.array([
        e for e in itertools.product(range(degree // 2 + 1), repeat=3)
        if 0 < sum(e) <= degree // 2
    ])
    powers = exponents.sum(axis=1)
    target = poch(.5, exponents).prod(axis=1)
    moments = np.array([
        np.mean(np.prod(x[:, None, :] ** (2 * exponents[None, :, :]), axis=2), axis=0)
        for x in angular
    ]).T
    # Redundant equations in each homogeneous degree have the same radial
    # dependence. The independent moments determine the fit, but acceptance
    # always also checks every required moment via validated().
    select = []
    for k in range(1, degree // 2 + 1):
        ids = np.where(powers == k)[0]
        matrix = np.c_[moments[ids] / target[ids, None], np.ones(len(ids))]
        _, r, pivot = qr(matrix.T, pivoting=True, mode="economic")
        rank = np.sum(abs(r.diagonal()) > 1e-10)
        select.extend(ids[pivot[:rank]])
    return angular, powers[select], moments[select] / target[select, None]


def fit(types, degree, rng, deadline):
    angular, powers, moments = setup(degree)
    sizes = np.array([len(angular[i]) for i in types])
    count = int(sizes.sum())
    matrix = moments[:, types] * sizes[None, :] / count
    # Approximate radial quantiles of the squared radius, Gamma(3/2).
    # Larger orbits usually carry more of the interior mass.
    order = np.argsort(sizes + rng.uniform(-20, 20, len(types)))[::-1]
    t = np.zeros(len(types))
    cumulative = 0.
    for i in order:
        mass = sizes[i] / count
        t[i] = gamma.ppf(min(.999, cumulative + mass / 2), 1.5)
        cumulative += mass
    t *= rng.uniform(.8, 1.2, len(t))

    def moments_at(t, jac=False):
        if time.monotonic() > deadline:
            raise TimeoutError
        if not jac:
            return (matrix * t[None, :] ** powers[:, None]).sum(axis=1) - 1
        return matrix * powers[:, None] * t[None, :] ** (powers[:, None] - 1)

    try:
        result = least_squares(
            moments_at, np.maximum(t, 1e-4),
            jac=lambda t: moments_at(t, True), bounds=(1e-4, np.inf),
            max_nfev=150, gtol=1e-12, ftol=1e-12, xtol=1e-12,
        )
    except (TimeoutError, ValueError, np.linalg.LinAlgError):
        return None, np.inf
    error = np.max(abs(result.fun))
    if error > 1e-11:
        return None, error
    t = result.x
    x = np.vstack([angular[j] * np.sqrt(v) for j, v in zip(types, t)])
    weights = np.full(count, 1 / count)
    if pdist(x).min() < .005:
        return None, error
    if validated(DOMAIN, degree, x, weights, "PI", "equal_weights") is None:
        return None, error
    return (x, t), error


def record(degree, x, method, script, seed, command):
    """Create a proposed rule. Certification is left to the Atlas CI."""
    count = len(x)
    return dict(
        id=f"CA-E3-{degree:02d}-{count}-PI-EQW",
        family="equal_weights",
        domain=DOMAIN,
        degree=degree,
        dimension=3,
        points=count,
        quality="PI",
        nodes=x.tolist(),
        weights=np.full(count, atlas.VOL[DOMAIN] / count).tolist(),
        status="proposed",
        origin="found",
        author="Cubature Atlas numerical search",
        method=method,
        reproduce=dict(script=script, seed=seed, command=command),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--min-n", type=int, required=True)
    parser.add_argument("--max-n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=80)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.degree < 2 or not 1 <= args.min_n <= args.max_n or args.seconds <= 0:
        parser.error("degree >= 2, valid node count range and positive time required")
    rng = np.random.default_rng(args.seed)
    deadline = time.monotonic() + args.seconds
    cap = args.max_n
    args.out.mkdir(parents=True, exist_ok=True)
    command = shlex.join([
        "python", SCRIPT, "--degree", str(args.degree), "--min-n", str(args.min_n),
        "--max-n", str(args.max_n), "--seed", str(args.seed), "--seconds",
        str(args.seconds), "--out", "results",
    ])
    attempts = 0
    best = np.inf
    # Store counts rather than entire orbit lists until a trial uses a layout.
    layouts = []
    for i in range(cap // 12 + 1):
        for j in range(cap // 20 + 1):
            for k in range(cap // 30 + 1):
                if time.monotonic() >= deadline:
                    break
                count = 12 * i + 20 * j + 30 * k
                if args.min_n <= count <= cap and i + j + k >= args.degree // 2 + 1:
                    layouts.append((count, i, j, k))
            if time.monotonic() >= deadline:
                break
        if time.monotonic() >= deadline:
            break
    while time.monotonic() < deadline:
        items = [r for r in layouts if max(args.min_n, cap - 50) <= r[0] <= cap]
        if not items:
            break
        count, i, j, k = items[int(rng.integers(len(items)))]
        types = [0] * i + [1] * j + [2] * k
        attempts += 1
        solution, error = fit(types, args.degree, rng, min(deadline, time.monotonic() + .8))
        if error < best or solution:
            best = min(best, error)
            print("trial", count, np.bincount(types, minlength=3), error, flush=True)
        if solution is None:
            continue
        x, t = solution
        rule = record(
            args.degree, x,
            "Equal fixed point weights on concentric regular icosahedra, dodecahedra "
            "and icosidodecahedra, with radii fit to the independent radial and angular moments.",
            SCRIPT, args.seed, command,
        )
        write_rule(args.out / (rule["id"] + ".json"), rule)
        print("FOUND", rule["id"], "shells", len(types), "radii", np.sort(np.sqrt(t)), flush=True)
        cap = count - 1
        if cap < args.min_n:
            break
    print("attempts", attempts, "best", best, flush=True)


if __name__ == "__main__":
    main()
