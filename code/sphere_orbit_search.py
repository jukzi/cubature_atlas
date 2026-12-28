"""Search for cubature rules on the sphere S^2 (surface of the unit ball) with octahedral symmetry Oh (48 maps).

The rule is a union of orbits: a1 (6 points (1,0,0)), a2 (12 points (1,1,0)/sqrt 2), a3 (8 points (1,1,1)/sqrt 3),
b (24 points (s,s,c)), c (24 points (cos t, sin t, 0)) and d (48 points, two angles); every orbit has one weight.
Because the inversion is among the maps, odd degrees follow from the even ones, and the Oh-invariant even polynomials
on the sphere are spanned by I2^a I3^b with I2 = x^2 y^2 + y^2 z^2 + z^2 x^2, I3 = x^2 y^2 z^2 (4a + 6b <= n).  The
equations are sum_i w_i I2(x_i)^a I3(x_i)^b = integral over the sphere; their number equals the dimension of the
invariant space.  The start is deterministic: orbit angles from the golden-ratio sequence, equal weights.

    python code/sphere_orbit_search.py --degree 25 --orbits a1,a2,a3,b,c,b,c,b,c,b,c --out DIR
"""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from sphere_harmonic_kernels import real_rows as native_rows,real_rows_fast
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

GROUP = []
for _p in itertools.permutations(range(3)):
    for _s in itertools.product([1, -1], repeat=3):
        _g = np.zeros((3, 3))
        for _i in range(3):
            _g[_i, _p[_i]] = _s[_i]
        GROUP.append(_g)

PHI = (math.sqrt(5) - 1) / 2


def invariant_exponents(n):
    return [(a, b) for b in range(n // 6 + 1) for a in range((n - 6 * b) // 4 + 1)]


def sphere_monomial(p, q, r):
    """Integral of x^(2p) y^(2q) z^(2r) over the unit sphere."""
    return 2.0 * math.exp(math.lgamma(p + .5) + math.lgamma(q + .5) + math.lgamma(r + .5) - math.lgamma(p + q + r + 1.5))


def invariant_moments(n):
    """Exact integrals of I2^a I3^b: expand into monomials with positive integer coefficients."""
    out = {}
    for a, b in invariant_exponents(n):
        poly = {(0, 0, 0): 1}
        for _ in range(a):
            new = {}
            for (i, j, k), c in poly.items():
                for e in ((2, 2, 0), (0, 2, 2), (2, 0, 2)):
                    key = (i + e[0], j + e[1], k + e[2])
                    new[key] = new.get(key, 0) + c
            poly = new
        for _ in range(b):
            poly = {(i + 2, j + 2, k + 2): c for (i, j, k), c in poly.items()}
        out[(a, b)] = sum(c * sphere_monomial(i // 2, j // 2, k // 2) for (i, j, k), c in poly.items())
    return out


def base_point(kind, t):
    if kind == "a1":
        return np.array([1.0, 0, 0])
    if kind == "a2":
        return np.array([1.0, 1.0, 0]) / math.sqrt(2)
    if kind == "a3":
        return np.ones(3) / math.sqrt(3)
    if kind == "b":
        return np.array([math.sin(t[0]) / math.sqrt(2), math.sin(t[0]) / math.sqrt(2), math.cos(t[0])])
    if kind == "c":
        return np.array([math.cos(t[0]), math.sin(t[0]), 0.0])
    z = math.sin(t[0])
    r = math.cos(t[0])
    return np.array([r * math.cos(t[1]), r * math.sin(t[1]), z])


def orbit_points(p):
    seen = {}
    for g in GROUP:
        q = g @ p
        seen[tuple(np.round(q, 12))] = q
    return np.array(list(seen.values()))


def npar(kind):
    return {"b": 1, "c": 1, "d": 2}.get(kind, 0)


class Problem:
    def __init__(self, degree, kinds):
        self.n = degree
        self.kinds = kinds
        self.ex = invariant_exponents(degree)
        mom = invariant_moments(degree)
        self.target = np.array([mom[e] for e in self.ex])
        self.unknowns = len(kinds) + sum(npar(k) for k in kinds)

    def harmonics(self, X):
        """Rows sum_i w Y_lm(x_i) for even l <= n, m >= 0 (real and imaginary part) as a matrix (rows, points)."""
        from scipy.special import sph_harm_y
        th = np.arccos(np.clip(X[:, 2], -1, 1))
        ph = np.arctan2(X[:, 1], X[:, 0])
        if real_rows_fast is not None:
            return native_rows(self.n,True,th,ph,False,orthonormal=False)[0]
        rows = []
        for l in range(0, self.n + 1, 2):
            for m in range(l + 1):
                y = sph_harm_y(l, m, th, ph)
                rows.append(y.real)
                if m:
                    rows.append(y.imag)
        return np.array(rows)

    def full_residual(self, v):
        X, W = self.nodes(v)
        F = self.harmonics(X) @ W
        F[0] -= math.sqrt(4 * math.pi)
        return F

    def select_rows(self, v0):
        """Indices of k = len(ex) independent equations (pivoted QR of the Jacobian at v0, finite differences)."""
        from scipy.linalg import qr
        F0 = self.full_residual(v0)
        J = np.empty((len(F0), len(v0)))
        for j in range(len(v0)):
            h = 1e-6
            vv = v0.copy()
            vv[j] += h
            J[:, j] = (self.full_residual(vv) - F0) / h
        _, _, piv = qr(J.T, mode="economic", pivoting=True)
        return np.sort(piv[:len(self.ex)])

    def unpack(self, v):
        k = len(self.kinds)
        w = v[:k]
        t, pos = [], k
        for kind in self.kinds:
            m = npar(kind)
            t.append(v[pos:pos + m])
            pos += m
        return w, t

    def nodes(self, v):
        w, t = self.unpack(v)
        X, W = [], []
        for kind, wi, ti in zip(self.kinds, w, t):
            pts = orbit_points(base_point(kind, ti))
            X.append(pts)
            W.append(np.full(len(pts), wi))
        return np.vstack(X), np.concatenate(W)

    def residual(self, v):
        w, t = self.unpack(v)
        out = np.zeros(len(self.ex))
        for kind, wi, ti in zip(self.kinds, w, t):
            pts = orbit_points(base_point(kind, ti))
            x2, y2, z2 = pts[:, 0] ** 2, pts[:, 1] ** 2, pts[:, 2] ** 2
            i2, i3 = x2 * y2 + y2 * z2 + z2 * x2, x2 * y2 * z2
            for r, (a, b) in enumerate(self.ex):
                out[r] += wi * float(np.sum(i2 ** a * i3 ** b))
        return (out - self.target) / self.target

    def start(self):
        k = len(self.kinds)
        ncount = sum(len(orbit_points(base_point(kd, np.array([.3, .2])))) for kd in self.kinds)
        w0 = np.full(k, 4 * math.pi / ncount)
        pars = []
        for i, kind in enumerate(self.kinds):
            u = ((i + 1) * PHI) % 1.0
            u2 = ((i + 1) * PHI * PHI + .5) % 1.0
            if kind == "b":
                pars.append([.05 + (math.acos(1 / math.sqrt(3)) * 2 - .1) * u])
            elif kind == "c":
                pars.append([.05 + (math.pi / 4 - .1) * u])
            elif kind == "d":
                pars.append([.05 + (math.pi / 2 - .1) * u * .6, .05 + (math.pi / 4 - .1) * u2])
        return np.concatenate([w0] + [np.array(p) for p in pars])

    def solve(self, v0=None, max_nfev=30):
        v0 = self.start() if v0 is None else v0
        self.rows = self.select_rows(v0)
        sol = least_squares(lambda v: self.full_residual(v)[self.rows], v0, method="lm" if len(self.ex) >= len(v0) else "trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev * len(v0))
        return sol


def orbits_of_rule(X, W, tol=1e-9):
    """Split a fully symmetric rule into orbits: (kind, parameters, weight) with the parametrisation of base_point."""
    groups = {}
    for x, w in zip(X, W):
        key = tuple(np.round(sorted(np.abs(x), reverse=True), 8))
        groups.setdefault(key, []).append((x, w))
    out = []
    for key, items in groups.items():
        a, b, c = key
        w = float(np.mean([w for _, w in items]))
        if b < tol:
            out.append(("a1", [], w))
        elif c < tol and abs(a - b) < 1e-7:
            out.append(("a2", [], w))
        elif abs(a - c) < 1e-7:
            out.append(("a3", [], w))
        elif c < tol:
            out.append(("c", [math.atan2(b, a)], w))
        elif abs(a - b) < 1e-7:
            out.append(("b", [math.acos(c)], w))
        elif abs(b - c) < 1e-7:
            out.append(("b", [math.acos(a)], w))
        else:
            out.append(("d", [math.asin(c), math.atan2(b, a)], w))
    return out


def vector_of(orbs):
    return np.concatenate([[o[2] for o in orbs]] + [np.array(o[1], float) for o in orbs])


def eliminate(degree, X, W, target_nodes=0, log=print):
    """Node elimination on orbits: drop an orbit (the one with the smallest total weight first, then the next ones),
    re-solve the moment equations by Levenberg-Marquardt from the remaining orbits; accept the first drop that gives a
    positive rule and go on until no orbit can be dropped."""
    orbs = orbits_of_rule(X, W)
    best = None
    while True:
        kinds = [o[0] for o in orbs]
        pb = Problem(degree, kinds)
        w0 = np.array([o[2] for o in orbs])
        cnt = [len(orbit_points(base_point(k, np.array(o[1] + [0.0, 0.0])))) for k, o in zip(kinds, orbs)]
        if best is None:
            sol = pb.solve(vector_of(orbs))
            Xn, Wn = pb.nodes(sol.x)
            best = (Xn, Wn, kinds, sol.x)
            log("start: %d nodes, residual %.1e" % (len(Wn), np.abs(pb.full_residual(sol.x)).max()))
        progressed = False
        order = list(np.argsort(w0 * np.array(cnt)))
        cands = [("drop", i, [o for j, o in enumerate(orbs) if j != i]) for i in order]
        for i in order:
            if kinds[i] != "d":
                continue
            lat, lon = orbs[i][1]
            q = np.sort(np.abs(base_point("d", [lat, lon])))[::-1]
            u, v = (q[0] + q[1]) / 2, (q[1] + q[2]) / 2
            alts = [("c", [math.atan2(q[1], q[0])]),
                    ("b", [math.acos(q[2] / math.sqrt(2 * u * u + q[2] ** 2))]),
                    ("b", [math.acos(q[0] / math.sqrt(2 * v * v + q[0] ** 2))])]
            for kd, par in alts:
                cands.append(("demote", i, [o for j, o in enumerate(orbs) if j != i] + [(kd, par, orbs[i][2])]))
        for mode, drop, rest in cands:
            kd = [o[0] for o in rest]
            pr = Problem(degree, kd)
            if pr.unknowns < len(pr.ex):
                continue
            sol = pr.solve(vector_of(rest))
            res = np.abs(pr.full_residual(sol.x)).max()
            Xn, Wn = pr.nodes(sol.x)
            if res < 2e-14 and Wn.min() > 0 and len(set(map(tuple, np.round(Xn, 9)))) == len(Wn) and len(Wn) < len(best[1]):
                w, t = pr.unpack(sol.x)
                orbs = [(k, list(ti), float(wi)) for k, ti, wi in zip(kd, t, w)]
                best = (Xn, Wn, kd, sol.x)
                log("%s orbit %d (%s): %d nodes, unknowns %d, equations %d, residual %.1e, min weight %.2e" % (mode, drop, kinds[drop], len(Wn), pr.unknowns, len(pr.ex), res, Wn.min()))
                progressed = True
                break
        if not progressed or len(best[1]) <= target_nodes:
            return best


def extend(degree, nodes, weights, seed):
    """Continue a lower-degree octahedral rule, adding one orbit at a time."""
    from scipy.spatial.distance import pdist

    original = orbits_of_rule(nodes, weights)
    # Test even zonal harmonics along generic directions. Opposite signs
    # yield identical values, so 24 images suffice for the group average.
    directions = np.random.default_rng(seed).normal(size=(max(degree//12+3, 6), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    rotations = np.array(GROUP).reshape(6, 8, 3, 3)[:, :4].reshape(24, 3, 3)
    rays = (directions @ rotations).reshape(-1, 3)

    def fit(layout):
        kinds = [o[0] for o in layout]
        problem = Problem(degree, kinds)
        if problem.unknowns < len(problem.ex):
            return None
        sizes = np.array([len(orbit_points(base_point(k, p))) for k, p, _ in layout])

        def equations(v):
            mass, angles = problem.unpack(v)
            reps = np.array([base_point(k, p) for k, p in zip(kinds, angles)])
            dots = rays @ reps.T
            values = np.empty((degree//2+1, *dots.shape))
            previous = np.ones_like(dots)
            values[0] = previous
            current = dots
            for order in range(2, degree+1):
                following = ((2*order-1)*dots*current-(order-1)*previous)/order
                previous, current = current, following
                if order % 2 == 0:
                    values[order//2] = current
            averaged = values.reshape(len(values), 24, len(directions), len(layout)).mean(1)
            residual = averaged @ (mass*sizes)
            residual[0] -= 4*math.pi
            return residual.ravel()

        sol = least_squares(equations, vector_of(layout), method="lm", max_nfev=100,
                            gtol=1e-14, xtol=1e-14, ftol=1e-14)
        x, w = problem.nodes(sol.x)
        # Directional checks only drive the fit. Check every harmonic before saving.
        if not len(w) or w.min() <= 0 or pdist(x).min() < 1e-7 or np.max(abs(problem.full_residual(sol.x))) > 1e-12:
            return None
        return x, w

    additions = [("a1", []), ("a3", []), ("a2", []), ("b", [0.34]), ("c", [0.41]), ("d", [0.4, 0.15])]
    for kind, params in additions:
        if not params and any(o[0] == kind for o in original):
            continue
        result = fit(original + [(kind, params, min(weights)/4)])
        if result is None:
            continue
        while True:
            layout = orbits_of_rule(*result)
            for i in np.argsort([o[2] for o in layout]):
                smaller = fit(layout[:i]+layout[i+1:])
                if smaller:
                    result = smaller
                    break
            else:
                return result


def write_rule(outdir, degree, X, W, command, extension_seed=None):
    from atlas_symmetry import rule_symmetry_key
    from build_atlas import margin, moment_residual
    from rule_io import dumps_rule
    res = moment_residual("sphere", degree, X, W)
    assert res < 1e-11 and W.min() > 0 and margin("sphere", X) > -1e-12, (res, W.min())
    rule = dict(id="CA-S2-%02d-%d-PI-MSYM" % (degree, len(W)), family="minimal_fully_symmetric", domain="sphere", dimension=3, degree=degree,
                points=len(W), quality="PI", symmetry=rule_symmetry_key(dict(domain="sphere", nodes=X, weights=W)), origin="found",
                author="Claude (AI-assisted)",
                method="Orbit elimination on the sphere (surface of the ball) with octahedral symmetry: start from the supplied rule with its orbit parameters, drop the orbit of the smallest total weight (then the next one) while the moment equations of the Oh-invariant polynomials I2^a I3^b (4a + 6b <= n) remain solvable by Levenberg-Marquardt with positive weights.",
                reproduce=dict(script="code/sphere_orbit_search.py", seed=None, command=command),
                nodes=X.tolist(), weights=W.tolist())
    if extension_seed is not None:
        rule["method"] = "Add an octahedral orbit to a lower-degree rule, fit zonal harmonics and try orbit deletion."
        rule["reproduce"]["seed"] = extension_seed
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / (rule["id"] + ".json")
    path.write_text(dumps_rule(rule), encoding="utf8", newline="\n")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--orbits", default="", help="comma separated orbit kinds a1,a2,a3,b,c,d")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--from-rule", type=Path, help="rule file to start the orbit elimination from; --orbits is then ignored")
    ap.add_argument("--rule-dir", type=Path, help="write the rule file CA-S2-<degree>-<N>-PI-MSYM.json here")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.from_rule:
        from rule_io import unpack_rule
        d = unpack_rule(json.loads(a.from_rule.read_text(encoding="utf8")))
        X0, W0 = np.array(d["nodes"], float), np.array(d["weights"], float)
        if d["degree"] < a.degree:
            result = extend(a.degree, X0, W0, a.seed)
            if result is None:
                return
            Xn, Wn = result
        else:
            Xn, Wn, kinds, x = eliminate(a.degree, X0, W0)
        if a.rule_dir:
            write_rule(a.rule_dir, a.degree, Xn, Wn, " ".join(sys.argv),
                       a.seed if d["degree"] < a.degree else None)
        return
    kinds = a.orbits.split(",")
    pb = Problem(a.degree, kinds)
    print("equations %d, unknowns %d" % (len(pb.ex), pb.unknowns))
    sol = pb.solve()
    w, t = pb.unpack(sol.x)
    X, W = pb.nodes(sol.x)
    print("residual %.2e, nodes %d, min weight %.3e" % (np.abs(pb.residual(sol.x)).max(), len(W), W.min()))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / ("sphere_%d_%d.json" % (a.degree, len(W)))).write_text(json.dumps(dict(degree=a.degree, nodes=X.tolist(), weights=W.tolist(), kinds=kinds, x=sol.x.tolist())))


if __name__ == "__main__":
    main()
