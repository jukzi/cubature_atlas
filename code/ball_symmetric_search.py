"""Fully symmetric (octahedral group O_h) cubature rules on the unit ball B^3 by orbit removal.

Start: the spherical product rule (code/import_ball_literature.py, not stored in the atlas) of the smallest degree >= n (Lebedev-Laikov rule times
radial Gauss-Jacobi rule, computed by code/import_ball_literature.py), grouped into O_h orbits.  Then orbits are removed one
at a time (the lightest orbit first) and the moment equations of the invariant monomials x^2i y^2j z^2k (i >= j >= k,
i + j + k <= n / 2) are solved again by Levenberg-Marquardt from the remaining orbits; the last solution with positive
weights and all nodes inside the ball is kept.  Deterministic, no random numbers.

    python code/ball_symmetric_search.py --degree 9 --out DIR
"""
import argparse
import itertools
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from atlas_kernels import compiled
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual
from rule_io import dumps_rule

VOLUME = 4.0 * math.pi / 3.0
# orbit type: (free parameters -> (a, b, c) pattern), number of points
TYPES = {
    "center": (0, [None, None, None], 1),
    "axis": (1, [0, None, None], 6),
    "aaz": (1, [0, 0, None], 12),
    "aaa": (1, [0, 0, 0], 8),
    "abz": (2, [0, 1, None], 24),
    "aab": (2, [0, 0, 1], 24),
    "abc": (3, [0, 1, 2], 48),
}


def double_factorial(k):
    r = 1
    while k > 1:
        r *= k
        k -= 2
    return r


def invariant_exponents(n):
    out = []
    for i in range(n // 2 + 1):
        for j in range(i + 1):
            for k in range(j + 1):
                if i + j + k <= n // 2:
                    out.append((i, j, k))
    return out


def exact_moment(e):
    a, b, c = 2 * e[0], 2 * e[1], 2 * e[2]
    deg = a + b + c
    return 3 * double_factorial(a - 1) * double_factorial(b - 1) * double_factorial(c - 1) / ((deg + 3) * double_factorial(deg + 1))


class Orbit:
    def __init__(self, kind, params, weight):
        self.kind = kind
        self.params = np.array(params, dtype=float)
        self.weight = weight

    def _abc(self, p):
        k = self.kind
        if k == "center":
            return np.zeros(3)
        if k == "axis":
            return np.array([p[0], 0.0, 0.0])
        if k == "aaz":
            return np.array([p[0], p[0], 0.0])
        if k == "aaa":
            return np.array([p[0], p[0], p[0]])
        if k == "abz":
            return np.array([p[0], p[1], 0.0])
        if k == "aab":
            return np.array([p[0], p[0], p[1]])
        return np.array([p[0], p[1], p[2]])


# derivative of (a, b, c) with respect to the free parameters
DABC = {
    "center": np.zeros((3, 0)),
    "axis": np.array([[1.0], [0.0], [0.0]]),
    "aaz": np.array([[1.0], [1.0], [0.0]]),
    "aaa": np.array([[1.0], [1.0], [1.0]]),
    "abz": np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
    "aab": np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    "abc": np.eye(3),
}


def _orbit_terms(abc, permutations, exponents, mult, sums, gradients):
    """Evaluate every distinct permutation, differentiating powers safely at zero."""
    powers = np.empty(3)
    for perm in permutations:
        for i in range(len(exponents)):
            for c in range(3):
                powers[c] = abc[perm[c]] ** (2.0 * exponents[i, c])
            sums[i] += mult * (powers[0] * powers[1] * powers[2])
            for c in range(3):
                e = 2.0 * exponents[i, c]
                if e > 0.0:
                    others = powers[(c + 1) % 3] * powers[(c + 2) % 3]
                    gradients[i, perm[c]] += mult * (e * abc[perm[c]] ** (e - 1.0) * others)


_orbit_fast = compiled(_orbit_terms)


def orbit_sums(orb_abc, kind, E):
    """For the invariant exponents E (K x 3): sum over the orbit of x^2i y^2j z^2k and its derivative with respect to (a, b, c)."""
    mult = 2 ** sum(v != 0.0 for v in orb_abc)
    K = len(E)
    S = np.zeros(K)
    dS = np.zeros((K, 3))
    # Repeated coordinates share a permutation. Retain the first derivative mapping.
    unique = {}
    for perm in itertools.permutations(range(3)):
        q = tuple(orb_abc[c] for c in perm)
        unique.setdefault(q, perm)
    if _orbit_fast is not None and K >= 12 and E.shape == (K, 3):
        _orbit_fast(np.asarray(orb_abc, dtype=float), np.array(list(unique.values())), E, mult, S, dS)
        return S, dS
    for q, pidx in unique.items():
        val = np.ones(K)
        pw = [np.power(q[c], 2.0 * E[:, c]) for c in range(3)]
        for c in range(3):
            val = val * pw[c]
        S += mult * val
        for c in range(3):
            e = E[:, c]
            d = np.zeros(K)
            m = e > 0
            others = np.ones(K)
            for c2 in range(3):
                if c2 != c:
                    others = others * pw[c2]
            d[m] = 2.0 * e[m] * np.power(q[c], 2.0 * e[m] - 1.0) * others[m]
            dS[:, pidx[c]] += mult * d
    return S, dS


class System:
    def __init__(self, n):
        self.n = n
        self.E = np.array(invariant_exponents(n), dtype=float)
        self.target = np.array([exact_moment(tuple(int(v) for v in e)) for e in self.E])

    def unpack(self, orbits, x):
        out = []
        pos = 0
        for o in orbits:
            npar = TYPES[o.kind][0]
            out.append((x[pos], x[pos + 1:pos + 1 + npar]))
            pos += 1 + npar
        return out

    def residual(self, x, orbits):
        r = -self.target.copy()
        for o, (w, p) in zip(orbits, self.unpack(orbits, x)):
            S, _ = orbit_sums(o._abc(p), o.kind, self.E)
            r += w * S
        return r

    def jacobian(self, x, orbits):
        cols = []
        for o, (w, p) in zip(orbits, self.unpack(orbits, x)):
            S, dS = orbit_sums(o._abc(p), o.kind, self.E)
            cols.append(S[:, None])
            if TYPES[o.kind][0]:
                cols.append(w * dS @ DABC[o.kind])
        return np.hstack(cols)


def pack(orbits):
    x = []
    for o in orbits:
        x.append(o.weight)
        x.extend(o.params.tolist())
    return np.array(x)


def solve(system, orbits, max_nfev=200):
    x0 = pack(orbits)
    lo, hi = [], []
    for o in orbits:
        lo.append(1e-12)
        hi.append(np.inf)
        npar = TYPES[o.kind][0]
        lo.extend([0.0] * npar)
        hi.extend([1.0] * npar)
    x0 = np.clip(x0, np.array(lo) + 1e-12, np.array(hi) - 1e-12)
    sol = least_squares(system.residual, x0, jac=system.jacobian, args=(orbits,), bounds=(lo, hi), method="trf",
                        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev)
    out = []
    for o, (w, p) in zip(orbits, system.unpack(orbits, sol.x)):
        out.append(Orbit(o.kind, p, float(w)))
    return out, float(np.abs(sol.fun).max())


def classify(point, tol=1e-9):
    a, b, c = sorted((abs(v) for v in point), reverse=True)
    if c <= tol and b <= tol and a <= tol:
        return "center", []
    if b <= tol:
        return "axis", [a]
    if c <= tol:
        return ("aaz", [a]) if abs(a - b) <= tol else ("abz", [a, b])
    if abs(a - b) <= tol and abs(b - c) <= tol:
        return "aaa", [a]
    if abs(a - b) <= tol:
        return "aab", [a, c]
    if abs(b - c) <= tol:
        return "aab", [b, a]
    return "abc", [a, b, c]


def orbits_of(X, W):
    seen = {}
    for x, w in zip(X, W):
        kind, params = classify(x)
        key = (kind, tuple(round(p, 8) for p in params))
        if key not in seen:
            seen[key] = (kind, params, w)
    return [Orbit(k, p, w / VOLUME) for k, p, w in seen.values()]


def expand(orbits):
    X, W = [], []
    for o in orbits:
        abc = o._abc(o.params)
        pts = set()
        for q in itertools.permutations(abc):
            for s in itertools.product((1, -1), repeat=3):
                pts.add(tuple(float(si * qi) + 0.0 for si, qi in zip(s, q)))
        for p in sorted(pts):
            X.append(list(p))
            W.append(o.weight * VOLUME)
    return np.array(X), np.array(W)


def start_rule(n):
    from import_ball_literature import rules
    for r in rules(max(n + 12, 20)):
        if r["degree"] >= n:
            return np.array(r["nodes"]), np.array(r["weights"]), r["degree"]
    raise ValueError("no start rule")


def valid(orbits, X, W, n):
    return W.min() > 0 and margin("ball", X) > 1e-9 and moment_residual("ball", n, X, W) < 1e-13


def degraded(orbit):
    """Orbits of a smaller type near the given one: (kind, params) in the order of decreasing point reduction."""
    a, b, c = sorted((float(v) for v in orbit._abc(orbit.params)), reverse=True)
    k = orbit.kind
    out = []
    if k == "abc":
        out += [("aab", [(a + b) / 2, c]), ("aab", [(b + c) / 2, a]), ("abz", [a, b]), ("abz", [a, c]), ("abz", [b, c]),
                ("aaa", [(a + b + c) / 3])]
    elif k == "aab":
        out += [("aaa", [(2 * a + c) / 3]), ("aaz", [a]), ("axis", [c]), ("axis", [a])]
    elif k == "abz":
        out += [("aaz", [(a + b) / 2]), ("axis", [a]), ("axis", [b])]
    elif k == "aaz":
        out += [("axis", [a])]
    elif k == "aaa":
        out += [("axis", [a])]
    elif k == "axis":
        out += [("center", [])]
    return [(kk, pp) for kk, pp in out if TYPES[kk][2] < TYPES[k][2]]


def search(n, log=print):
    X, W, d0 = start_rule(n)
    system = System(n)
    orbits = orbits_of(X, W)
    orbits, res = solve(system, orbits)
    Xs, Ws = expand(orbits)
    if not valid(orbits, Xs, Ws, n):
        log("start rule of degree %d does not re-solve (residual %.2e)" % (d0, res))
        return None
    # spare orbits of the small types, weight nearly zero: they are the first to go if the rule does not need them
    best = orbits + [Orbit("center", [], 1e-10), Orbit("axis", [0.5], 1e-10), Orbit("aaa", [0.4], 1e-10), Orbit("aaz", [0.5], 1e-10)]
    log("degree %d: start %d orbits, %d points (product rule of degree %d)" % (n, len(orbits), len(Ws), d0))
    improved = True
    while improved:
        improved = False
        order = sorted(range(len(best)), key=lambda i: best[i].weight * TYPES[best[i].kind][2])
        moves = [(i, None) for i in order] if len(best) > 1 else []
        for i in order:
            for kind, par in degraded(best[i]):
                moves.append((i, (kind, par)))
        for i, change in moves:
            if change is None:
                trial = best[:i] + best[i + 1:]
            else:
                trial = best[:i] + [Orbit(change[0], change[1], best[i].weight)] + best[i + 1:]
            sol, res = solve(system, trial)
            Xs, Ws = expand(sol)
            if res < 1e-14 and valid(sol, Xs, Ws, n):
                best = sol
                improved = True
                log("  %d points left (residual %.1e)" % (len(Ws), res))
                break
    return expand(best)


def halton(i, base):
    f, r = 1.0, 0.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


RECIPES = {"abc": ["abc"], "aab": ["aab"], "abz": ["abz"], "aab-abz": ["aab", "abz"], "mixed": ["abc", "aab", "abz"]}


def targeted_start(n, ratio, offset=0, recipe="mixed"):
    """Orbits with about ratio * K unknowns (K = number of invariant moment equations): per radial shell an axis, a body diagonal
    and a face diagonal orbit, then generic orbits of the types abc, aab, abz in turn; directions from the Halton sequence in the
    fundamental domain a >= b >= c >= 0 of the octahedral group, radii at the Gauss-Jacobi nodes of the shells."""
    from import_ball_literature import radial_rule
    K = len(invariant_exponents(n))
    m = (n // 2 + 2) // 2
    rho, _ = radial_rule(m)
    target = ratio * K
    orbits = [Orbit("center", [], 1.0 / (4 * K))]
    unknowns = 1
    for r in rho:
        for kind, par in (("axis", [0.9 * r]), ("aaa", [0.9 * r / math.sqrt(3)]), ("aaz", [0.9 * r / math.sqrt(2)])):
            orbits.append(Orbit(kind, par, 1.0 / (4 * K)))
            unknowns += 1 + len(par)
    kinds = RECIPES[recipe]
    t = offset
    while unknowns < target + 1e-9 + (0 if offset == 0 else 0):
        r = rho[t % len(rho)] * 0.95
        kind = kinds[(t // len(rho)) % len(kinds)]
        u = np.array([halton(t + 1, 2), halton(t + 1, 3), halton(t + 1, 5)])
        v = np.sort(np.abs(u - 0.5) * 2 + 0.05)[::-1]
        v = v / np.linalg.norm(v) * r
        if kind == "abc":
            par = [v[0], v[1], v[2]]
        elif kind == "aab":
            par = [v[0], v[2]]
        else:
            par = [v[0], v[1]]
        orbits.append(Orbit(kind, par, 1.0 / (4 * K)))
        unknowns += 1 + len(par)
        t += 1
    return orbits


def search_targeted(n, log=print, recipe="mixed", start_points=None):
    system = System(n)
    ratios = (1.0, 1.15, 1.3, 1.45, 1.6, 1.8, 2.0, 2.4)
    if start_points:
        # Project the historical count onto realizable octahedral layouts.
        def distance(ratio):
            orbits = targeted_start(n, ratio, 0, recipe)
            count = sum(TYPES[o.kind][2] for o in orbits)
            return abs(count-start_points)
        ratios = sorted(ratios, key=distance)
    for ratio in ratios:
        for offset in range(0, 6):
            orbits = targeted_start(n, ratio, offset * 7, recipe)
            sol, res = solve(system, orbits, max_nfev=1500)
            Xs, Ws = expand(sol)
            log("ratio %.2f offset %d: %d orbits, %d points, residual %.1e" % (ratio, offset, len(sol), len(Ws), res))
            if res < 1e-14 and valid(sol, Xs, Ws, n):
                return sol
    return None


def polish(n, best, log=print):
    system = System(n)
    improved = True
    while improved:
        improved = False
        order = sorted(range(len(best)), key=lambda i: best[i].weight * TYPES[best[i].kind][2])
        moves = [(i, None) for i in order] if len(best) > 1 else []
        for i in order:
            for kind, par in degraded(best[i]):
                moves.append((i, (kind, par)))
        for i, change in moves:
            trial = best[:i] + best[i + 1:] if change is None else best[:i] + [Orbit(change[0], change[1], best[i].weight)] + best[i + 1:]
            sol, res = solve(system, trial)
            Xs, Ws = expand(sol)
            if res < 1e-14 and valid(sol, Xs, Ws, n):
                best = sol
                improved = True
                log("  %d points left (residual %.1e)" % (len(Ws), res))
                break
    return best


def _mapped_values(X,permutations,exponents,N,values):
    powers=np.empty((3,N+1))
    for j in range(len(X)):
        for ax in range(3):
            powers[ax,0]=1.
            xx=X[j,ax]*X[j,ax]
            for k in range(1,N+1):
                powers[ax,k]=powers[ax,k-1]*xx
        for i in range(len(exponents)):
            a,b,c=exponents[i]
            total=0.
            for p in permutations:
                total+=powers[p[0],a]*powers[p[1],b]*powers[p[2],c]
            values[j,i]=total/len(permutations)


_mapped_values_fast=compiled(_mapped_values)


def mapped_values(X,permutations,exponents):
    if _mapped_values_fast is not None:
        values=np.empty((len(X),len(exponents)))
        _mapped_values_fast(X,permutations,exponents,int(np.max(exponents)),values)
        return values
    squares=np.power(X[:,permutations],2)
    return (squares[:,:,None,:]**exponents).prod(-1).mean(1)


def mapped_orbits(system, orbits, max_nfev=100):
    """Fit octahedral orbits using a radial map and squared weight parameters."""
    exponents = system.E.astype(int)
    permutations = np.array(list(itertools.permutations(range(3))))
    # Average over all permutations. Even exponents already cancel signs.
    def product_moment(a, b):
        return np.mean([exact_moment(tuple(map(int, a+b[p]))) for p in permutations])

    gram = np.array([[product_moment(a, b) for b in exponents] for a in exponents])
    scale = np.linalg.inv(np.linalg.cholesky(gram))
    sizes = np.array([TYPES[o.kind][2] for o in orbits])
    count = int(sizes.sum())

    def unpack(v):
        result = []
        for orbit, (w, p) in zip(orbits, system.unpack(orbits, v)):
            point = orbit._abc(p)
            params = p / np.sqrt(1 + point @ point)
            result.append(Orbit(orbit.kind, params, w*w/count))
        return result

    def residual(v):
        trial = unpack(v)
        x = np.array([o._abc(o.params) for o in trial])
        mass = np.array([o.weight for o in trial]) * sizes
        values = mapped_values(x,permutations,exponents)
        return scale @ (mass @ values - system.target)

    initial = []
    for orbit in orbits:
        x = orbit._abc(orbit.params)
        initial.append(np.sqrt(orbit.weight*count))
        initial.extend(orbit.params/np.sqrt(max(1-x@x, 0.001)))
    sol = least_squares(residual, initial, max_nfev=max_nfev, gtol=1e-14, ftol=1e-14, xtol=1e-14)
    return unpack(sol.x)


def mapped_search(n, start_points, recipe, log):
    """Skip redundant starts, then remove complete orbits from a valid fit."""
    from scipy.spatial.distance import pdist

    system = System(n)

    def try_fit(orbits):
        if sum(1+len(o.params) for o in orbits) < len(system.E):
            return None
        fit = mapped_orbits(system, orbits)
        x, w = expand(fit)
        if valid(fit, x, w, n) and pdist(x).min() > 1e-7:
            return fit

    layouts = {}
    for ratio in (1.15, 1.3, 1.45, 1.6, 1.8):
        for offset in range(3):
            start = targeted_start(n, ratio, 7*offset, recipe)
            layouts.setdefault(tuple(pack(start)), start)
    for start in sorted(layouts.values(), key=lambda o: abs(len(expand(o)[1])-start_points)):
        best = try_fit(start)
        if not best:
            continue
        while True:
            log(f"Trying orbit removal from {len(expand(best)[1])} nodes")
            order = sorted(range(len(best)), key=lambda i: best[i].weight*TYPES[best[i].kind][2])
            for i in order:
                smaller = try_fit(best[:i]+best[i+1:])
                if smaller:
                    best = smaller
                    break
            else:
                return expand(best)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recipe", default="mixed", choices=sorted(RECIPES))
    ap.add_argument("--start-points", type=int, help="preferred total size for targeted layouts")
    ap.add_argument("--targeted", action="store_true", help="start from an orbit count of about 1.0 to 2.4 times the number of invariant equations")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)
    got = None
    if a.targeted and a.start_points and 12 <= a.degree <= 15:
        got = mapped_search(a.degree, a.start_points, a.recipe, log)
    if a.targeted and got is None:
        sol = search_targeted(a.degree, log, a.recipe, a.start_points)
        got = expand(polish(a.degree, sol, log)) if sol else None
    elif not a.targeted:
        got = search(a.degree, log=log)
    if got is None:
        return
    X, W = got
    n = a.degree
    sym = rule_symmetry_key(dict(domain="ball", nodes=X, weights=W))
    rule = dict(id="CA-B3-%02d-%d-PI-MSYM" % (n, len(W)), family="minimal_fully_symmetric", domain="ball", dimension=3, degree=n,
                points=len(W), quality="PI", origin="found", symmetry=sym,
                method=("Targeted start with about 1.0 to 2.4 times as many unknowns as invariant moment equations, then orbit removal; " if a.targeted else "Orbit removal from the Lebedev x Gauss-Jacobi product rule of the same or next degree, ") + "octahedral symmetry, Levenberg-Marquardt on the invariant moments (code/ball_symmetric_search.py).",
                reproduce=dict(script="code/ball_symmetric_search.py", seed=None, command="python code/ball_symmetric_search.py --degree %d%s --out DIR" % (n, " --targeted" if a.targeted else "")),
                nodes=X.tolist(), weights=W.tolist())
    if a.targeted and a.start_points:
        rule["reproduce"]["command"] += f" --start-points {a.start_points}"
    path = a.out / (rule["id"] + ".json")
    path.write_text(dumps_rule(rule), encoding="utf8")
    print(path, len(W), sym)


if __name__ == "__main__":
    main()
