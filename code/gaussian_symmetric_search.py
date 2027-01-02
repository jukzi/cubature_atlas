"""Positive B_d Gaussian cubature using invariant Hermite moments and analytic Jacobians."""
import argparse
from collections import Counter
import itertools
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from numba import njit
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from search_memory import dense_element_budget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from rule_io import load_rule, write_rule
import atlas_symmetry
import build_atlas as atlas

DOMAINS = {"plane_gauss": 2, "space_gauss": 3, "hyperspace_gauss": 4}
FAMILY = "minimal_fully_symmetric"


def partitions(n, minimum=1, max_parts=None):
    if n == 0:
        yield ()
    if max_parts == 0:
        return
    for k in range(minimum, n + 1):
        for tail in partitions(n - k, k, None if max_parts is None else max_parts - 1):
            yield (k,) + tail


def labels(d, mult):
    return [0] * (d - sum(mult)) + [j + 1 for j, k in enumerate(mult) for _ in range(k)]


def orbit_size(d, p):
    denominator = math.factorial(d - sum(p)) * math.prod(math.factorial(k) for k in p)
    return 2 ** sum(p) * math.factorial(d) // denominator


def orbit_types(d):
    # Ordered compositions are needed: (1,2) and (2,1) of positive coordinate
    # multiplicities differ in the sorted chamber.
    def compositions(n):
        if not n:
            yield ()
        for k in range(1, n + 1):
            for tail in compositions(n - k):
                yield (k,) + tail
    return sorted([p for n in range(d + 1) for p in compositions(n)],
                  key=lambda p: (orbit_size(d, p), p))


def equations(d, q):
    exps = []
    for n in range(q//2+1):
        for p in partitions(n, max_parts=d):
            if len(p) <= d:
                exps.append((0,)*(d-len(p))+p)
    return np.array([[tuple(2 * e[j] for j in p)
                      for p in itertools.permutations(range(d))] for e in exps], dtype=np.int64)


@njit(cache=True)
def invariant_system(u, coords, starts, eqs, degree):
    m, perms, d = eqs.shape
    r = np.zeros(m)
    J = np.zeros((m, len(u)))
    for o in range(len(starts)):
        start = starts[o]
        end = starts[o + 1] if o + 1 < len(starts) else len(u)
        k = end - start - 1
        w = u[end - 1]
        xs = np.zeros(k + 1)
        for j in range(k):
            xs[j + 1] = xs[j] + u[start + j]
        H = np.zeros((k + 1, degree + 1))
        H[:, 0] = 1
        if degree:
            H[:, 1] = math.sqrt(2) * xs
        for i in range(1, degree):
            H[:, i + 1] = math.sqrt(2 / (i + 1)) * xs * H[:, i] - math.sqrt(i / (i + 1)) * H[:, i - 1]
        for j in range(m):
            value = 0.
            deriv = np.zeros(k)
            for p in range(perms):
                product = 1.
                for c in range(d):
                    product *= H[coords[o, c], eqs[j, p, c]]
                value += product / perms
                for c in range(d):
                    group = coords[o, c]
                    exponent = eqs[j, p, c]
                    if group == 0 or exponent == 0:
                        continue
                    term = math.sqrt(2 * exponent) * H[group, exponent - 1]
                    for b in range(d):
                        if b != c:
                            term *= H[coords[o, b], eqs[j, p, b]]
                    for g in range(group):
                        deriv[g] += term / perms
            r[j] += w * value
            J[j, end - 1] = value
            for g in range(k):
                J[j, start + g] = w * deriv[g]
    r[0] -= 1.
    return r, J


def layout_points(d, layout):
    return sum(orbit_size(d, p) for p in layout)


def parameters(layout, d):
    coords = np.array([labels(d, p) for p in layout], dtype=np.int64)
    starts = np.cumsum([0] + [len(p) + 1 for p in layout[:-1]], dtype=np.int64)
    return coords, starts


def starts_from_rule(path, d):
    rule = load_rule(path)
    x = np.asarray(rule["nodes"])
    w = np.asarray(rule["weights"])
    table = {}
    for p, mass in zip(x, w):
        key = tuple(np.round(np.sort(np.abs(p)), 11))
        table.setdefault(key, []).append(mass)
    layout, u = [], []
    for key, masses in table.items():
        groups = sorted(Counter(a for a in key if a > 1e-10).items())
        shape = tuple(count for _, count in groups)
        if len(masses) != orbit_size(d, shape) or np.ptp(masses) > 1e-10 * max(1., abs(masses[0])):
            raise ValueError("warm source is not fully signed-permutation symmetric")
        layout.append(shape)
        u.extend(np.diff([0.] + [a for a, _ in groups]))
        u.append(sum(masses) / math.pi ** (d / 2))
    return layout, np.asarray(u), rule


def layouts(d, cap, need, rank, deadline, degree):
    types = orbit_types(d)
    sizes = [orbit_size(d, p) for p in types]
    counts = [0] * len(types)
    ratio = [max((len(types[j])+1)/sizes[j] for j in range(i+1)) for i in range(len(types))]
    def visit(i, remain, unknowns):
        if time.monotonic() > deadline:
            return
        if i < 0:
            if remain == 0 and unknowns >= need:
                layout = [p for p, c in zip(types, counts) for _ in range(c)]
                if max(map(sum, layout), default=0) >= min(d, degree//2):
                    yield layout
            return
        if unknowns + remain * ratio[i] < need:
            return
        limit = remain // sizes[i] if types[i] else min(remain, 1)
        for c in (range(limit, -1, -1) if degree > 9 else range(limit + 1)):
            counts[i] = c
            yield from visit(i - 1, remain - c * sizes[i], unknowns + c * (len(types[i]) + 1))
            if time.monotonic() > deadline:
                return
        counts[i] = 0
    for n in (range(cap, rank-1, -1) if degree > 9 else range(rank, cap + 1)):
        yield from visit(len(types) - 1, n, 0)
        if time.monotonic() > deadline:
            return


def random_start(layout, d, degree, rng):
    gaps, masses = [], []
    order = rng.permutation(len(layout))
    for j, p in enumerate(layout):
        radial = math.sqrt(.5 + (degree + 1) * (order[j] + .5) / len(layout))
        if p:
            a = np.sort(rng.uniform(.25, 1.25, len(p)))
            a *= radial / math.sqrt(np.dot(p, a*a))
            gaps.append(np.diff(np.r_[0., a]))
        else:
            gaps.append(np.empty(0))
            radial = 0
        masses.append(orbit_size(d, p) * math.exp(-radial*radial) * rng.uniform(.7, 1.3))
    masses = np.array(masses)
    masses /= masses.sum()
    return np.concatenate([np.r_[g, w] for g, w in zip(gaps, masses)])


def expand(layout, d, u):
    x, w = [], []
    offset = 0
    for p in layout:
        k = len(p)
        vals = np.r_[0., np.cumsum(u[offset:offset + k])]
        mass = u[offset + k]
        offset += k + 1
        reps = sorted(set(itertools.permutations(labels(d, p))))
        for rep in reps:
            active = [j for j in range(d) if rep[j]]
            for signs in itertools.product((-1, 1), repeat=len(active)):
                v = vals[np.array(rep)].copy()
                v[active] *= signs
                x.append(v)
                w.append(mass * math.pi ** (d / 2) / orbit_size(d, p))
    return np.asarray(x), np.asarray(w)


def fit(layout, d, q, eq, u, deadline):
    coords, starts = parameters(layout, d)
    cache = None
    best = (np.inf, None)
    def evaluate(z):
        nonlocal cache, best
        if time.monotonic() > deadline:
            raise TimeoutError
        if cache is None or not np.array_equal(cache[0], z):
            r, J = invariant_system(z, coords, starts, eq, q)
            cache = z.copy(), r, J
            norm = float(np.max(np.abs(r)))
            if norm < best[0]:
                best = norm, z.copy()
        return cache[1:]
    try:
        s = least_squares(lambda z: evaluate(z)[0], u, jac=lambda z: evaluate(z)[1],
                          bounds=(0, np.inf), x_scale="jac", ftol=1e-13, xtol=1e-13,
                          gtol=1e-13, max_nfev=500)
    except (TimeoutError, np.linalg.LinAlgError, ValueError):
        norm, z = best
    else:
        norm, z = float(np.max(np.abs(s.fun))), s.x
    if z is None or norm > 1e-10 or np.min(z) <= 0.:
        return None, norm
    return z, norm


def valid(domain, degree, layout, u):
    x, w = expand(layout, DOMAINS[domain], u)
    if np.min(w) <= 0 or not np.isfinite(x).all():
        return None
    if len(x) > 1 and cKDTree(x).query(x, k=2)[0][:, 1].min() <= 1e-9:
        return None
    if atlas.moment_residual(domain, degree, x, w) > atlas.RES_TOL:
        return None
    return x, w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", required=True, choices=DOMAINS)
    p.add_argument("--degree", required=True, type=int)
    p.add_argument("--target", required=True, type=int, help="maximum node count")
    p.add_argument("--tries", type=int, default=5)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--family", choices=(FAMILY,), default=FAMILY)
    p.add_argument("--from-rule", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if min(a.degree, a.target, a.tries, a.seconds) <= 0:
        p.error("positive degree, target, tries and seconds required")
    d = DOMAINS[a.domain]
    # Bound the workspace by available RAM, not an arbitrary degree limit.
    eq_upper = math.comb(d + a.degree//2, d)
    if eq_upper * math.factorial(d) * d > dense_element_budget():
        print("Gaussian invariant system exceeds available workspace", flush=True)
        return
    eq = equations(d, a.degree)
    rng = np.random.default_rng(a.seed)
    end = time.monotonic() + a.seconds
    cap = a.target
    rank = math.comb(d + a.degree//2, d)
    a.out.mkdir(parents=True, exist_ok=True)
    source = None
    warm = []
    if a.from_rule:
        try:
            layout, z, source = starts_from_rule(a.from_rule, d)
        except ValueError as exc:
            print(exc, flush=True)
        else:
            starts = parameters(layout, d)[1]
            for i, p0 in enumerate(layout):
                l = layout[:i] + layout[i+1:]
                if layout_points(d, l) <= cap and sum(len(p) + 1 for p in l) >= len(eq):
                    warm.append((l, np.delete(z, np.arange(starts[i], starts[i] + len(p0) + 1))))
            if layout_points(d, layout) <= cap:
                warm.insert(0, (layout, z))
    cmd = shlex.join(["python", "code/gaussian_symmetric_search.py", "--domain", a.domain,
                      "--degree", str(a.degree), "--target", str(a.target), "--tries", str(a.tries),
                      "--seed", str(a.seed), "--seconds", str(a.seconds), "--family", a.family,
                      *([] if a.from_rule is None else ["--from-rule", str(a.from_rule)]), "--out", "results"])
    def attempt(layout, u):
        nonlocal cap
        n = layout_points(d, layout)
        if n < rank or n > cap or time.monotonic() > end:
            return
        if len(eq)*len(u) + min(len(eq),len(u))**2 > dense_element_budget():
            return
        z, norm = fit(layout, d, a.degree, eq, u, min(end, time.monotonic()+max(2, a.seconds/10)))
        print(f"{a.domain} degree={a.degree} N={n} layout={layout} residual={norm:.3e}", flush=True)
        r = valid(a.domain, a.degree, layout, z) if z is not None else None
        if r is None:
            return
        x, w = r
        name = f"CA-E{d}-{a.degree:02d}-{n}-PI-MSYM"
        method = "Fully signed-permutation symmetric invariant orthonormal Hermite fit with analytic Jacobian."
        command, seed = cmd, a.seed
        if source is not None:
            method += " Warm high rule: " + source.get("method", "")
            rep = source.get("reproduce") or {}
            if rep.get("command"):
                command = rep["command"] + " && " + command
            if rep.get("seed") is not None:
                seed = [*np.atleast_1d(rep["seed"]).tolist(), seed]
        rec = dict(id=name, family=a.family, domain=a.domain, degree=a.degree,
                   dimension=d, points=n, quality="PI", nodes=x.tolist(), weights=w.tolist(),
                   status="proposed", origin="found", author="Cubature Atlas numerical search", method=method,
                   reproduce=dict(script="code/gaussian_symmetric_search.py", seed=seed, command=command))
        if not atlas_symmetry.best_symmetric_rule(rec):
            return
        write_rule(a.out/(name+".json"), rec)
        print("FOUND", name, flush=True)
        cap = n - 1
    for l, z in warm:
        attempt(l,z)
    for l in layouts(d, cap, len(eq), rank, end, a.degree):
        if cap < rank or time.monotonic() >= end:
            break
        n = layout_points(d,l)
        if n > cap:
            continue
        for _ in range(a.tries):
            if n > cap or time.monotonic() >= end:
                break
            attempt(l,random_start(l,d,a.degree,rng))


if __name__ == "__main__":
    main()
