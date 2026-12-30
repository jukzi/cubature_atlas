"""Symmetric rule search on the spherical shell and the torus surface, from small point counts upwards.

For a degree n every symmetry group of tools/orbit_domain_proof.py and every composition of orbit types with enough
unknowns is listed, ordered by the number of nodes; the first composition that a Levenberg-Marquardt run solves wins.
The equations are the invariant polynomials, orthonormalised with a product quadrature.  PI rules have free positive
weights (--boundary: collocated nodes on both spheres of the shell), --equal searches equal weights (nodes are the only unknowns).

    python code/orbit_domain_search.py --domain torus --degrees 1-8 --out out_dir [--equal]
"""
import argparse
import itertools
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import orbit_domain_proof as od  # noqa: E402

R = od.TORUS_R


# ------------------------------------------------------------------ orbit types

def fixed_space(mats):
    """Orthonormal basis of the vectors fixed by all matrices."""
    if not mats:
        return np.eye(3)
    a = np.vstack([m - np.eye(3) for m in mats])
    _, s, vt = np.linalg.svd(a)
    return vt[int((s > 1e-9).sum()):].T


def shell_types(group):
    """(size, basis, parameter count, reusable) for every class of fixed subspaces."""
    mats = [od.shell_matrix(g) for g in sorted(group)]
    spaces = {}
    elements = [None] + mats
    for a, b in itertools.combinations_with_replacement(range(len(elements)), 2):
        basis = fixed_space([elements[i] for i in (a, b) if elements[i] is not None])
        if not basis.shape[1]:
            continue
        stab = [m for m in mats if np.abs(m @ basis - basis).max() < 1e-9]
        basis = fixed_space(stab)
        proj = np.round(basis @ basis.T, 8)
        key = min(tuple((np.round(g @ proj @ g.T, 8) + 0.0).ravel()) for g in mats)
        spaces.setdefault(key, (basis, len(stab)))
    out = []
    for basis, stab in spaces.values():
        d = basis.shape[1]
        dirs = [basis]
        if d == 1 and not any(np.abs(g @ basis + basis).max() < 1e-9 for g in mats):
            dirs.append(-basis)
        for b in dirs:
            out.append((len(mats) // stab, b, d, True))
    return out


def torus_types(m, group):
    """(size, (frozen u, frozen v) in units of pi or None, parameter count, reusable)."""
    us = [None] + [Fraction(j, 2 * m) for j in range(4 * m)]
    vs = [None, Fraction(0), Fraction(1)]
    out, seen = [], set()
    for fu, fv in itertools.product(us, vs):
        stab = []
        for su, kk, sv in group:
            if su == 1 and kk % (2 * m):
                continue
            if su == -1 and (fu is None or (-fu + Fraction(kk, m) - fu) % 2):
                continue
            if sv == -1 and fv is None:
                continue
            stab.append((su, kk, sv))
        frozen = (fu is not None) + (fv is not None)
        if frozen:
            # the pattern must be forced by the stabiliser
            if fu is not None and not any(g[0] == -1 for g in stab):
                continue
            if fv is not None and not any(g[2] == -1 for g in stab):
                continue
            orbit = []
            for su, kk, sv in group:
                orbit.append((None if fu is None else (su * fu + Fraction(kk, m)) % 2,
                              None if fv is None else (sv * fv) % 2))
            key = frozenset(orbit)
            if key in seen:
                continue
            seen.add(key)
        out.append((len(group) // len(stab), (fu, fv), 2 - frozen, frozen < 2))
    return out


# ------------------------------------------------------------------ equations

def quadrature(dom, n):
    """Points and weights exact for polynomials of degree 2n."""
    if dom == "shell":
        t, wt = np.polynomial.legendre.leggauss(n + 2)
        r = 0.75 + 0.25 * t
        wr = 0.25 * wt * r ** 2
        z, wz = np.polynomial.legendre.leggauss(n + 1)
        phi = 2 * math.pi * np.arange(2 * n + 2) / (2 * n + 2)
        RR, Z, P = np.meshgrid(r, z, phi, indexing="ij")
        s = np.sqrt(1 - Z ** 2)
        pts = np.stack([RR * s * np.cos(P), RR * s * np.sin(P), RR * Z], -1).reshape(-1, 3)
        w = (wr[:, None, None] * wz[None, :, None] * np.full(len(phi), 2 * math.pi / len(phi))[None, None, :]).ravel()
        return pts, w
    nu, nv = 2 * n + 2, 2 * n + 4
    u = 2 * math.pi * np.arange(nu) / nu
    v = 2 * math.pi * np.arange(nv) / nv
    U, V = [a.ravel() for a in np.meshgrid(u, v, indexing="ij")]
    w = (R + np.cos(V)) * (2 * math.pi / nu) * (2 * math.pi / nv)
    return np.stack([U, V], 1), w


class Shell:
    def __init__(self, n, group):
        self.n = n
        eqs = od.shell_equations(n, group)
        self.monos = sorted({e for eq in eqs for _, e in eq})
        col = {e: i for i, e in enumerate(self.monos)}
        C = np.zeros((len(eqs), len(self.monos)))
        for q, eq in enumerate(eqs):
            for c, e in eq:
                C[q, col[e]] = float(c)
        self.C = C
        self.E = np.array(self.monos)
        pts, w = quadrature("shell", n)
        phi = C @ self.mono(pts)[0]
        # orthonormalise the invariant functions; volume normalised to 1
        U, s, _ = np.linalg.svd(phi * np.sqrt(w / w.sum()), full_matrices=False)
        if s[-1] < 1e-13 * s[0]:
            raise ValueError("ill-conditioned basis")
        self.T = (U / s).T
        self.target = self.T @ (phi @ (w / w.sum()))
        self.C = self.T @ C
        self.neq = len(eqs)

    def mono(self, pts, grad=False):
        pw = [pts[:, a][None, :] ** np.arange(self.n + 1)[:, None] for a in range(3)]
        E = self.E
        f = [pw[a][E[:, a]] for a in range(3)]
        val = f[0] * f[1] * f[2]
        if not grad:
            return val, None
        g = []
        for a in range(3):
            d = E[:, a][:, None] * pw[a][np.maximum(E[:, a] - 1, 0)]
            for b in range(3):
                if b != a:
                    d = d * f[b]
            g.append(d)
        return val, g

    def build(self, types):
        self.types = types

    def start(self, rng):
        p = []
        for t in self.types:
            d = t[2]
            y = rng.normal(size=d)
            if len(t) == 4:                               # the radius of a boundary orbit is fixed
                p.append(rng.uniform(-1.2, 1.2))
            if d > 1:
                p.extend(y / np.linalg.norm(y))
        return np.array(p)

    def nodes(self, p, grad=False):
        x = np.zeros((len(self.types), 3))
        jac = []
        i = 0
        for o, kind in enumerate(self.types):
            basis, d = kind[1], kind[2]
            if len(kind) == 4:
                r = 0.75 + 0.2499 * math.sin(p[i])
                dr = 0.2499 * math.cos(p[i])
                i += 1
            else:
                r, dr = kind[4], None
            J = []
            if d == 1:
                direction = basis[:, 0]
                if dr is not None:
                    J.append(dr * direction)
            else:
                y = p[i:i + d]
                ny = np.linalg.norm(y)
                direction = basis @ (y / ny)
                dd = basis @ ((np.eye(d) - np.outer(y, y) / ny ** 2) / ny)
                if dr is not None:
                    J.append(dr * direction)
                J += [r * dd[:, k] for k in range(d)]
                i += d
            x[o] = r * direction
            jac.append(J)
        return x, jac

    def evaluate(self, p, w):
        """Residual, derivative by the node parameters, derivative by the orbit weight fractions."""
        x, jac = self.nodes(p)
        val, g = self.mono(x, True)
        size = np.array([t[0] for t in self.types], float)
        A = (self.C @ val) * size
        f = A @ w - self.target
        G = [(self.C @ g[a]) * size * w for a in range(3)]
        cols = []
        for o, J in enumerate(jac):
            for vec in J:
                cols.append(G[0][:, o] * vec[0] + G[1][:, o] * vec[1] + G[2][:, o] * vec[2])
        return f, np.array(cols).T.reshape(self.neq, len(cols)), A

    def expand(self, p, w, group):
        x, _ = self.nodes(p)
        out = []
        for o in range(len(self.types)):
            pts = []
            for g in sorted(group):
                y = od.shell_matrix(g) @ x[o] + 0.0
                if not any(np.abs(y - z).max() < 1e-7 for z in pts):
                    pts.append(y)
            out += [(y, w[o]) for y in pts]
        return out


class Torus:
    def __init__(self, n, m, group):
        self.n, self.m = n, m
        eqs = od.torus_basis(n, m, group)
        self.k, self.trig, self.p, self.c = [np.array(a) for a in zip(*eqs)]
        pts, w = quadrature("torus", n)
        phi = self.values(pts[:, 0], pts[:, 1])[0]
        U, s, _ = np.linalg.svd(phi * np.sqrt(w / w.sum()), full_matrices=False)
        if s[-1] < 1e-13 * s[0]:
            raise ValueError("ill-conditioned basis")
        self.T = (U / s).T
        self.target = self.T @ (phi @ (w / w.sum()))
        self.neq = len(eqs)

    def values(self, u, v, grad=False):
        k, t, p, c = self.k[:, None], self.trig[:, None], self.p[:, None], self.c[:, None]
        rho = (R + np.cos(v)) / (R + 1.0)
        sv = np.sin(v)
        cu, su = np.cos(k * u), np.sin(k * u)
        fu = np.where(t == 0, cu, su)
        pr = rho[None, :] ** p
        ps = sv[None, :] ** c
        val = pr * ps * fu
        if not grad:
            return val, None, None
        du = pr * ps * np.where(t == 0, -k * su, k * cu)
        dpr = p * rho[None, :] ** np.maximum(p - 1, 0) * (-sv / (R + 1.0))
        dps = c * sv[None, :] ** np.maximum(c - 1, 0) * np.cos(v)
        dv = (dpr * ps + pr * dps) * fu
        return val, du, dv

    def build(self, types):
        self.types = types

    def nparams(self):
        return sum(t[2] for t in self.types)

    def start(self, rng):
        return rng.uniform(0, 2 * math.pi, self.nparams())

    def angles(self, p):
        U, V, cols = [], [], []
        i = 0
        for o, (size, frozen, d, _) in enumerate(self.types):
            a = []
            for t in (0, 1):
                if frozen[t] is None:
                    a.append(p[i])
                    cols.append((o, t))
                    i += 1
                else:
                    a.append(math.pi * float(frozen[t]))
            U.append(a[0])
            V.append(a[1])
        return np.array(U), np.array(V), cols

    def evaluate(self, p, w):
        U, V, cols = self.angles(p)
        val, du, dv = self.values(U, V, True)
        size = np.array([t[0] for t in self.types], float)
        A = (self.T @ val) * size
        f = A @ w - self.target
        G = [(self.T @ du) * size * w, (self.T @ dv) * size * w]
        J = np.array([G[t][:, o] for o, t in cols]).T if cols else np.zeros((self.neq, 0))
        return f, J, A

    def expand(self, p, w, group):
        U, V, _ = self.angles(p)
        out = []
        for o in range(len(self.types)):
            seen = []
            for su, kk, sv in sorted(group):
                u = su * U[o] + math.pi * kk / self.m
                v = sv * V[o]
                r = R + math.cos(v)
                y = np.array([r * math.cos(u), r * math.sin(u), math.sin(v)]) + 0.0
                if not any(np.abs(y - z).max() < 1e-7 for z in seen):
                    seen.append(y)
            out += [(y, w[o]) for y in seen]
        return out


# ------------------------------------------------------------------ solver

def solve(sys_, rng, equal, iterations=150):
    """Levenberg-Marquardt; the weights are w = s^2 per orbit (PI) or fixed 1/N (equal).  Fractions of the volume."""
    types = sys_.types
    size = np.array([t[0] for t in types], float)
    N = size.sum()
    p = sys_.start(rng)
    npar = len(p)
    s = np.full(len(types), 1 / math.sqrt(N))

    def state(z):
        w = np.full(len(types), 1 / N) if equal else z[npar:] ** 2
        f, J, A = sys_.evaluate(z[:npar], w)
        if not equal:
            J = np.hstack([J, A * (2 * z[npar:])])
        return f, J

    z = p if equal else np.concatenate([p, s])
    f, J = state(z)
    cost = f @ f
    mu = 1e-2
    history = [cost]
    for it in range(iterations):
        g = J.T @ f
        H = J.T @ J
        try:
            d = -np.linalg.solve(H + mu * np.eye(len(z)), g)
        except np.linalg.LinAlgError:
            break
        step = np.linalg.norm(d)
        if step > 1.0:
            d *= 1.0 / step
        f2, J2 = state(z + d)
        c2 = f2 @ f2
        if c2 < cost:
            z, f, J, cost = z + d, f2, J2, c2
            mu = max(mu / 4, 1e-12)
        else:
            mu *= 8
        history.append(cost)
        if cost < 1e-24 or mu > 1e8:
            break
        if it == 40 and cost > 1e-3:
            break
        if it >= 60 and cost > 0.5 * history[-30]:
            break
    if cost > 1e-16:
        return None
    for _ in range(5):                                    # minimum-norm Newton polishing
        d = -np.linalg.lstsq(J, f, rcond=1e-12)[0]
        f2, J2 = state(z + d)
        if not f2 @ f2 < f @ f:
            break
        z, f, J = z + d, f2, J2
    w = np.full(len(types), 1 / N) if equal else z[npar:] ** 2
    if np.abs(f).max() > 1e-12 or w.min() < 1e-6 / N:
        return None
    return z[:npar], w


# ------------------------------------------------------------------ search

def lower_bound(dom, n):
    """A positive rule of degree n needs at least dim P_floor(n/2) nodes."""
    h = n // 2
    b = math.comb(h + 3, 3)
    if dom == "torus" and h >= 4:
        b -= math.comb(h - 1, 3)
    return b


def groups_of(dom):
    if dom == "torus":
        return od.torus_groups(12)
    out, seen = [], set()
    for g in od.shell_groups():
        key = min(tuple(sorted(od.sp_mul(od.sp_mul(h, x), inverse(h)) for x in g)) for h in od.SP_ALL)
        if key not in seen:
            seen.add(key)
            out.append((None, g))
    return out


def inverse(h):
    for k in od.SP_ALL:
        if od.sp_mul(h, k) == od.SP_ID:
            return k
    raise ValueError


def compositions(types, neq, equal, low, high, limit=40):
    """Orbit multisets with low <= nodes <= high and at least neq unknowns."""
    out = []
    order = sorted(range(len(types)), key=lambda i: -types[i][0])

    def rec(pos, chosen, nodes, unknowns):
        if len(out) > 20000:
            return
        if low <= nodes and unknowns >= neq and chosen:
            out.append((nodes, unknowns - neq, tuple(chosen)))
        if pos == len(order):
            return
        i = order[pos]
        size, _, d, reusable = types[i][:4]
        params = d - (len(types[i]) == 5)                 # a boundary orbit of the shell has a fixed radius
        u = params + (0 if equal else 1)
        rec(pos + 1, chosen, nodes, unknowns)
        count = 0
        add = []
        while nodes + size * (count + 1) <= high and (reusable or count < 1):
            count += 1
            add.append(i)
            if u == 0:
                break
            rec(pos + 1, chosen + add, nodes + size * count, unknowns + u * count)

    rec(0, [], 0, 0)
    return out


def candidates(dom, n, equal, low, high, deadline, boundary=False, min_group=1):
    """All (nodes, -surplus, group index, composition) with low <= nodes <= high."""
    out = []
    for gi, (m, group) in enumerate(groups_of(dom)):
        if time.time() > deadline:
            break
        order = len(group)
        if order < min_group:
            continue
        if boundary and order != 48:                      # boundary collocated rules are fully symmetric
            continue
        if order > 2 * high + 2 and dom == "torus":
            continue
        neq = len(od.torus_basis(n, m, group) if dom == "torus" else od.shell_equations(n, group))
        if neq > (2 if equal else 3) * high + 3:
            continue
        types = torus_types(m, group) if dom == "torus" else shell_types(group)
        if boundary:
            types = types + [(size, basis, d, d > 1, radius) for size, basis, d, _ in types for radius in (1.0, od.SHELL_R)]
        if len(types) > 40:
            continue
        comps = compositions(types, neq, equal, low, high)
        if boundary:                                      # both boundary spheres carry nodes
            comps = [c for c in comps if {1.0, od.SHELL_R} <= {types[i][4] for i in c[2] if len(types[i]) == 5}]
        # per point count only the compositions with the smallest surplus of unknowns
        best = {}
        for nodes, surplus, comp in comps:
            best.setdefault(nodes, []).append((surplus, comp))
        for nodes, lst in best.items():
            lst.sort()
            for surplus, comp in lst[:6]:
                out.append((nodes, neq, gi, [types[i] for i in comp], surplus, m, group))
    out.sort(key=lambda c: (c[0], -len(c[6]), c[4], c[2]))
    return out


def search(dom, n, equal, seconds, tries, high, out, low=None, seed=1, boundary=False, min_group=1):
    t0 = time.time()
    low = max(low or lower_bound(dom, n), 1)
    cands = candidates(dom, n, equal, low, high, t0 + seconds / 2, boundary, min_group)
    print("degree", n, "candidates", len(cands), "from", low, "listing", round(time.time() - t0, 1), "s", flush=True)
    systems = {}
    t1 = time.time()
    rounds = [max(tries // 4, 3)]
    current = None
    for c, (nodes, neq, gi, types, surplus, m, group) in enumerate(cands):
        if time.time() - t1 > seconds:
            break
        if nodes != current:
            current = nodes
            print("  trying N =", nodes, "at", round(time.time() - t1), "s", flush=True)
        if gi not in systems:
            try:
                systems[gi] = Torus(n, m, group) if dom == "torus" else Shell(n, group)
            except ValueError:
                systems[gi] = None
        sys_ = systems[gi]
        if sys_ is None:
            continue
        sys_.build(types)
        rng = np.random.default_rng([seed, n, c])
        t2 = time.time()
        for attempt in range(tries):
            if time.time() - t2 > seconds / 40 + 2:
                break
            r = solve(sys_, rng, equal)
            if r is None:
                continue
            p, w = r
            pts = sys_.expand(p, w, group)
            if len(pts) != nodes:
                continue
            X = np.array([x for x, _ in pts])
            d = np.linalg.norm(X[:, None] - X[None, :], axis=2) + 10 * np.eye(len(X))
            if d.min() < 1e-4:
                continue
            if boundary:
                import boundary_check
                W = np.array([wt for _, wt in pts])
                if not boundary_check.is_boundary_collocated(dom, X, W, n, "full"):
                    continue
            V = od.VOLUME[dom]
            rule = {"degree": n, "points": nodes, "group_order": len(group), "order_m": m, "equations": neq,
                    "seed": seed, "attempt": attempt,
                    "nodes": [[float(v) for v in x] + [float(V / nodes if equal else V * wt)] for x, wt in pts]}
            name = "%s-%s-%02d-%d.json" % (dom, "eqw" if equal else "sbp" if boundary else "pi", n, nodes)
            (out / name).write_text(json.dumps(rule))
            print("FOUND", dom, "equal" if equal else "PI", "degree", n, "N", nodes, "group", len(group), "m", m,
                  "time", round(time.time() - t1, 1), flush=True)
            return nodes
    print("degree", n, "nothing found up to N =", current, flush=True)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", choices=("shell", "torus"), required=True)
    ap.add_argument("--degrees", required=True, help="e.g. 1-8 or 4,6")
    ap.add_argument("--equal", action="store_true")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--tries", type=int, default=40)
    ap.add_argument("--max-points", type=int, default=200)
    ap.add_argument("--min-group", type=int, default=1, help="only symmetry groups of at least this order (faster for high degrees)")
    ap.add_argument("--boundary", action="store_true", help="shell: fully symmetric with nodes on both boundary spheres")
    ap.add_argument("--min-points", type=int)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    degrees = []
    for part in args.degrees.split(","):
        a, _, b = part.partition("-")
        degrees += range(int(a), int(b or a) + 1)
    args.out.mkdir(parents=True, exist_ok=True)
    for n in degrees:
        search(args.domain, n, args.equal, args.seconds, args.tries, args.max_points, args.out, args.min_points, args.seed, args.boundary, args.min_group)


if __name__ == "__main__":
    main()
