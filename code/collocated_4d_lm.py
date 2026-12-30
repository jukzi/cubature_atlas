"""Fully symmetric boundary-collocated rules on the tesseract and pentatope.

Unknowns per orbit: free coordinates, volume orbit mass and (boundary orbits) a
facet mass.  Projected Levenberg-Marquardt solves the invariant volume and facet
moments; orbits are then deleted or moved to smaller orbit types."""

import argparse
import itertools
import json
import math
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def partitions(total_max, parts, smallest=1):
    """Partitions (non increasing, padded with zeros) of 0..total_max."""
    out = []
    for p in itertools.product(range(total_max + 1), repeat=parts):
        if sum(p) <= total_max and all(p[i] >= p[i + 1] for i in range(parts - 1)):
            out.append(p)
    return sorted(out, key=lambda q: (sum(q), q))


@njit(cache=True)
def box_eval(v, perms, start, norm, kmax):
    """Symmetrised Legendre invariants and their gradient at v."""
    d = len(v)
    L = np.zeros((d, 2 * kmax + 1))
    D = np.zeros((d, 2 * kmax + 1))
    for i in range(d):
        x = v[i]
        L[i, 0] = 1.0
        if kmax > 0:
            L[i, 1] = x
            D[i, 1] = 1.0
        for n in range(1, 2 * kmax):
            L[i, n + 1] = ((2 * n + 1) * x * L[i, n] - n * L[i, n - 1]) / (n + 1)
            D[i, n + 1] = D[i, n - 1] + (2 * n + 1) * L[i, n]
    m = len(start) - 1
    F = np.zeros(m)
    G = np.zeros((m, d))
    for r in range(m):
        c = norm[r] / (start[r + 1] - start[r])
        for q in range(start[r], start[r + 1]):
            val = 1.0
            for i in range(d):
                val *= L[i, 2 * perms[q, i]]
            F[r] += val * c
            for j in range(d):
                if perms[q, j] == 0:
                    continue
                g = 1.0
                for i in range(d):
                    g *= D[i, 2 * perms[q, i]] if i == j else L[i, 2 * perms[q, i]]
                G[r, j] += g * c
    return F, G


@njit(cache=True)
def simplex_eval(v, parent, var, H, lo, span):
    """Orthonormal invariants in the centred power sums p2..pd and gradient, by the stored Arnoldi recurrence."""
    d = len(v)
    mu = v - 1.0 / d
    m, k = len(parent), len(lo)
    z = np.zeros(k)
    dz = np.zeros((k, d))
    for a in range(k):
        p = 0.0
        for i in range(d):
            p += mu[i] ** (a + 2) * d ** (a + 1)
            dz[a, i] = (a + 2) * mu[i] ** (a + 1) * d ** (a + 1) * (2.0 / span[a])
        z[a] = 2.0 * (p - lo[a]) / span[a] - 1.0
    F = np.zeros(m)
    G = np.zeros((m, d))
    F[0] = 1.0 / H[0, 0]
    for r in range(1, m):
        a, s = var[r], parent[r]
        val = z[a] * F[s]
        g = z[a] * G[s] + F[s] * dz[a]
        for j in range(r):
            h = H[j, r]
            val -= h * F[j]
            for i in range(d):
                g[i] -= h * G[j, i]
        F[r] = val / H[r, r]
        G[r] = g / H[r, r]
    return F, G


class BoxBasis:
    def __init__(self, dim, degree):
        parts = partitions(degree // 2, dim)
        perms = []
        start = [0]
        norm = []
        for p in parts:
            q = sorted(set(itertools.permutations(p)))
            perms.extend(q)
            start.append(len(perms))
            norm.append(math.sqrt(len(q) * math.prod(4 * i + 1 for i in p)))
        self.perms = np.array(perms, np.int64)
        self.start = np.array(start, np.int64)
        self.norm = np.array(norm)
        self.kmax = degree // 2
        self.size = len(parts)
        self.rhs = np.zeros(self.size)
        self.rhs[0] = 1.0

    def __call__(self, v):
        return box_eval(v, self.perms, self.start, self.norm, self.kmax)


@lru_cache(maxsize=None)
def simplex_data(slots, degree):
    """Orthonormalise the power sum monomials by QR on a conical Gauss product rule."""
    from scipy.special import roots_jacobi
    k = slots - 1
    expo = [e for e in itertools.product(*(range(degree // (a + 2) + 1) for a in range(k)))
            if sum((a + 2) * e[a] for a in range(k)) <= degree]
    expo.sort(key=lambda e: (sum((a + 2) * e[a] for a in range(k)), e))
    rules = []
    for i in range(k):
        t, w = roots_jacobi(degree + 1, k - 1 - i, 0)
        rules.append(list(zip((t + 1) / 2, w / w.sum())))
    V, W = [], []
    for combo in itertools.product(*rules):
        rest = 1.0
        lam = []
        weight = 1.0
        for u, w in combo:
            lam.append(rest * u)
            rest *= 1 - u
            weight *= w
        lam.append(rest)
        mu = [a - 1 / slots for a in lam]
        V.append([sum(m ** (a + 2) for m in mu) * slots ** (a + 1) for a in range(k)])
        W.append(weight)
    V = np.array(V)
    vertex = [((1 - 1 / slots) ** (a + 2) + (slots - 1) * (-1 / slots) ** (a + 2)) * slots ** (a + 1) for a in range(k)]
    lo = np.minimum(V.min(0), 0.0)
    span = np.maximum(V.max(0), vertex) - lo
    Z = 2 * (V - lo) / span - 1
    # Vandermonde with Arnoldi: every basis function is a variable times an earlier one, orthogonalised
    index = {e: r for r, e in enumerate(expo)}
    m = len(expo)
    parent = np.zeros(m, np.int64)
    var = np.zeros(m, np.int64)
    H = np.zeros((m, m))
    root = np.sqrt(W)
    Q = np.zeros((len(W), m))
    H[0, 0] = np.linalg.norm(root)
    Q[:, 0] = root / H[0, 0]
    for r in range(1, m):
        e = expo[r]
        a = max(i for i in range(k) if e[i])
        parent[r] = index[e[:a] + (e[a] - 1,) + e[a + 1:]]
        var[r] = a
        q = Z[:, a] * Q[:, parent[r]]
        for _ in range(2):
            h = Q[:, :r].T @ q
            q = q - Q[:, :r] @ h
            H[:r, r] += h
        H[r, r] = np.linalg.norm(q)
        Q[:, r] = q / H[r, r]
    return parent, var, H, lo, span


class SimplexBasis:
    def __init__(self, slots, degree):
        self.parent, self.var, self.H, self.lo, self.span = simplex_data(slots, degree)
        self.size = len(self.parent)
        self.rhs = np.zeros(self.size)
        self.rhs[0] = 1.0

    def __call__(self, v):
        return simplex_eval(v, self.parent, self.var, self.H, self.lo, self.span)


class Kind:
    """Orbit type: fixed multiplicities z (zeros), o (ones, box only) and free class multiplicities."""

    def __init__(self, box, z, o, free):
        self.box, self.z, self.o, self.free = box, z, o, tuple(free)
        dim = 4 if box else 5
        self.idx = []
        fixed = []
        for _ in range(z):
            self.idx.append(-1)
            fixed.append(0.0)
        for _ in range(o):
            self.idx.append(-1)
            fixed.append(1.0)
        for j, m in enumerate(free):
            self.idx += [j] * m
            fixed += [0.0] * m
        self.idx = np.array(self.idx)
        self.fixed = np.array(fixed)
        self.n = len(free)
        mults = [z, o, *free]
        size = math.factorial(dim)
        for m in mults:
            size //= math.factorial(m)
        if box:
            size *= 2 ** (dim - z)
        self.size = size
        self.boundary = (o > 0) if box else (z > 0)
        self.E = np.zeros((dim, self.n))
        for i, j in enumerate(self.idx):
            if j >= 0:
                self.E[i, j] = 1.0
        if self.boundary:
            drop = int(np.where((self.idx < 0) & (self.fixed == (1.0 if box else 0.0)))[0][0])
            self.keep = np.array([i for i in range(dim) if i != drop])
        self.key = (z, o, tuple(sorted(free)))


def all_kinds(box):
    out = []
    dim = 4 if box else 5
    for z in range(dim + 1):
        for o in range(dim - z + 1 if box else 1):
            rest = dim - z - o
            for p in partitions(rest, rest) if rest else [()]:
                free = [x for x in p if x]
                if sum(free) != rest:
                    continue
                if not box and not free:
                    continue
                out.append(Kind(box, z, o, free))
    if not box:
        # One free class only: its value is determined by the normalisation.
        pass
    return out


class Problem:
    def __init__(self, domain, degree):
        self.box = domain == "tesseract"
        self.domain = domain
        self.degree = degree
        if self.box:
            self.vol = BoxBasis(4, degree)
            self.fac = BoxBasis(3, degree)
        else:
            self.vol = SimplexBasis(5, degree)
            self.fac = SimplexBasis(4, 2 * ((degree + 1) // 2))
        # evaluation noise of the simplex invariants grows with the degree
        self.tol = (3e-8 if degree >= 16 else 6e-9 if degree >= 15 else 4e-10) if not self.box and degree >= 13 else 1e-10
        self.kinds = all_kinds(self.box)
        self.kmap = {k.key: k for k in self.kinds}

    def evaluate(self, orbits, x, jac=True):
        nv, nf = self.vol.size, self.fac.size
        F = np.zeros(nv + nf)
        F[0] -= 1
        F[nv] -= 1
        J = np.zeros((nv + nf, len(x))) if jac else None
        pos = 0
        for k in orbits:
            t = x[pos:pos + k.n]
            q = pos + k.n
            if self.box:
                v = k.fixed + k.E @ t
                dv = k.E
            else:
                u = k.E @ t
                s = max(u.sum(), 1e-12)
                v = u / s
                dv = (k.E - np.outer(v, k.E.sum(0))) / s
            f, g = self.vol(v)
            mass = x[q]
            F[:nv] += mass * f
            if jac:
                J[:nv, pos:q] = mass * (g @ dv)
                J[:nv, q] = f
            if k.boundary:
                f2, g2 = self.fac(v[k.keep])
                fm = x[q + 1]
                F[nv:] += fm * f2
                if jac:
                    J[nv:, pos:q] = fm * (g2 @ dv[k.keep])
                    J[nv:, q + 1] = f2
                pos = q + 2
            else:
                pos = q + 1
        return F, J

    def bounds(self, orbits):
        lo, hi = [], []
        for k in orbits:
            lo += [0.0] * k.n + [1e-7] + ([1e-6] if k.boundary else [])
            hi += [1.0] * k.n + [2.0] + ([2.0] if k.boundary else [])
        return np.array(lo), np.array(hi)

    def solve(self, orbits, x, iters=60, tol=2e-14):
        """Projected Levenberg-Marquardt with an active set at the bounds."""
        lo, hi = self.bounds(orbits)
        x = np.clip(x, lo, hi)
        F, J = self.evaluate(orbits, x)
        r = np.linalg.norm(F)
        lam = 1e-3
        history = []
        for it in range(iters):
            if r < tol:
                break
            g = J.T @ F
            free = ~(((x <= lo) & (g > 0)) | ((x >= hi) & (g < 0)))
            delta = np.zeros_like(x)
            failed = False
            # variables that would leave their bounds are put on the bound and the rest is solved again
            for _ in range(6):
                A = J[:, free]
                # minimum norm form: (A A^T + lam I) y = F + J_fixed delta
                M = A @ A.T
                M[np.diag_indices_from(M)] += lam
                try:
                    delta[free] = -A.T @ np.linalg.solve(M, F + J[:, ~free] @ delta[~free])
                except np.linalg.LinAlgError:
                    failed = True
                    break
                out = free & ((x + delta < lo) | (x + delta > hi))
                if not out.any():
                    break
                delta[out] = np.clip(x + delta, lo, hi)[out] - x[out]
                free = free & ~out
            if failed:
                lam *= 10
                continue
            xn = np.clip(x + delta, lo, hi)
            Fn, _ = self.evaluate(orbits, xn, False)
            rn = np.linalg.norm(Fn)
            if rn < r:
                x = xn
                r = rn
                F, J = self.evaluate(orbits, x)
                lam = max(lam * 0.2, 1e-14)
            else:
                lam *= 8
                if lam > 1e8:
                    break
            history.append(r)
            if len(history) > 15 and history[-1] > 0.6 * history[-15] and r > max(1e-9, self.tol):
                break
        return x, r


def split(orbits, x):
    out = []
    pos = 0
    for k in orbits:
        n = k.n + (2 if k.boundary else 1)
        out.append((k, x[pos:pos + n].copy()))
        pos += n
    return out


def join(items):
    return [k for k, _ in items], np.concatenate([p for _, p in items])


def nodes_of(orbits):
    return sum(k.size for k in orbits)


def specialise(prob, k, p):
    """All smaller orbit types reachable by fixing or merging one free class."""
    t = list(p[:k.n])
    mv = p[k.n]
    fm = p[k.n + 1] if k.boundary else 0.02 * mv
    if not prob.box:
        s = sum(m * a for m, a in zip(k.free, t))
        t = [a / s for a in t]
    out = []

    def make(z, o, classes):
        classes = sorted(classes, key=lambda c: c[0])
        key = (z, o, tuple(m for m, _ in classes))
        nk = prob.kmap.get(key)
        if nk is None:
            return
        # match values to the class order of the stored kind
        pool = list(classes)
        vals = []
        for m in nk.free:
            for c in pool:
                if c[0] == m:
                    vals.append(c[1])
                    pool.remove(c)
                    break
        q = vals + [mv] + ([fm] if nk.boundary else [])
        dist = 0.0
        out.append((nk, np.array(q), dist))

    classes = list(zip(k.free, t))
    for i, (m, a) in enumerate(classes):
        others = classes[:i] + classes[i + 1:]
        before = len(out)
        make(k.z + m, k.o, others)
        if len(out) > before:
            out[-1] = (out[-1][0], out[-1][1], a)
        if prob.box:
            before = len(out)
            make(k.z, k.o + m, others)
            if len(out) > before:
                out[-1] = (out[-1][0], out[-1][1], 1 - a)
    for i, j in itertools.combinations(range(len(classes)), 2):
        m, a = classes[i]
        n, b = classes[j]
        others = [c for q, c in enumerate(classes) if q not in (i, j)]
        before = len(out)
        make(k.z, k.o, others + [(m + n, (m * a + n * b) / (m + n))])
        if len(out) > before:
            out[-1] = (out[-1][0], out[-1][1], abs(a - b))
    return out


def reduce(prob, orbits, x, rng, deadline):
    """Greedy node elimination."""
    while time.time() < deadline:
        items = split(orbits, x)
        moves = []
        total = sum(p[k.n] for k, p in items)
        for i, (k, p) in enumerate(items):
            moves.append((k.size * (rng.random() + 0.05) / (p[k.n] / total * len(items) + 0.03), i, None))
            for nk, q, dist in specialise(prob, k, p):
                gain = k.size - nk.size
                if gain > 0:
                    moves.append((gain * (rng.random() + 0.05) / (dist * 3 + 0.05) * 0.3, i, (nk, q)))
        moves.sort(key=lambda m: -m[0])
        done = False
        for _, i, repl in moves:
            trial = items[:i] + ([repl] if repl else []) + items[i + 1:]
            if not trial:
                continue
            orb, y = join(trial)
            y2, r = prob.solve(orb, y, 40)
            if r > prob.tol and r < 0.05:
                y2, r = prob.solve(orb, y2, 60)
            if r < prob.tol:
                y2, r = prob.solve(orb, y2, 20, 1e-15)
                orbits, x = orb, y2
                done = True
                break
            if time.time() > deadline:
                break
        if not done:
            break
    return orbits, x


def random_start(prob, rng, factor):
    """Random orbit multiset with enough unknowns; fixed orbits at most once."""
    need = (prob.vol.size + prob.fac.size) * factor
    orbits = []
    used = set()
    have = 0
    nb = 0
    boundary_need = prob.fac.size * factor
    while have < need or nb < boundary_need:
        if nb < boundary_need:
            pool = [k for k in prob.kinds if k.boundary]
        else:
            pool = prob.kinds
        weights = [(k.n + 1 + k.boundary) / k.size ** 0.5 for k in pool]
        k = rng.choices(pool, weights)[0]
        if k.n == 0 or (not prob.box and k.n == 1):
            if k.key in used:
                continue
            used.add(k.key)
        orbits.append(k)
        have += k.n + 1 + k.boundary
        if k.boundary:
            nb += k.n + 1
    x = []
    for k in orbits:
        x += [rng.random() for _ in range(k.n)]
        x += [rng.random() * 2 / len(orbits)]
        if k.boundary:
            x += [rng.random() * 2 / max(1, sum(o.boundary for o in orbits))]
    return orbits, np.array(x)


def mutate(prob, orbits, x, rng):
    """Replace a few orbits by random orbits of smaller total size."""
    items = split(orbits, x)
    count = min(rng.choice([1, 1, 2, 2, 3, 4]), len(items) - 1)
    removed = 0
    lost = 0
    for _ in range(count):
        i = rng.choices(range(len(items)), [k.size ** 0.7 for k, _ in items])[0]
        k, _ = items.pop(i)
        removed += k.size
        lost += k.n + 1 + k.boundary
    limit = removed - 1 if rng.random() < 0.85 else removed + 24
    used = {k.key for k, _ in items if k.n == 0 or (not prob.box and k.n == 1)}
    gained = 0
    size = 0
    for _ in range(40):
        k = rng.choices(prob.kinds, [(o.n + 1 + o.boundary) / o.size ** 0.7 for o in prob.kinds])[0]
        if size + k.size > limit or k.key in used:
            continue
        if k.n == 0 or (not prob.box and k.n == 1):
            used.add(k.key)
        q = [rng.random() for _ in range(k.n)] + [rng.random() / len(items)]
        if k.boundary:
            q.append(rng.random() * 0.2)
        items.append((k, np.array(q)))
        size += k.size
        gained += k.n + 1 + k.boundary
        if gained >= lost + rng.randrange(3):
            break
    orb, y = join(items)
    if rng.random() < 0.3:
        y = y + np.array([rng.gauss(0, 0.03) for _ in y])
    return orb, y


def enlarge(prob, orbits, x, rng):
    """Add a few random orbits to a solution and solve again, so that other orbits can be eliminated."""
    items = split(orbits, x)
    mean = sum(p[k.n] for k, p in items) / len(items)
    used = {k.key for k, _ in items if k.n == 0 or (not prob.box and k.n == 1)}
    count = rng.choice([1, 2, 2, 3, 4, 6])
    added = 0
    while added < count:
        k = rng.choices(prob.kinds, [(o.n + 1 + o.boundary) / o.size ** 0.6 for o in prob.kinds])[0]
        if k.key in used:
            continue
        if k.n == 0 or (not prob.box and k.n == 1):
            used.add(k.key)
        q = [rng.random() for _ in range(k.n)] + [mean * rng.random() * 0.5]
        if k.boundary:
            q.append(mean * rng.random() * 0.5)
        items.append((k, np.array(q)))
        added += 1
    return join(items)


def lobatto_product(degree):
    """Tensor product Gauss-Lobatto rule on the tesseract, exact to the given degree (large start for elimination)."""
    m = degree // 2 + 2
    inner = np.sort(np.real(np.polynomial.legendre.Legendre.basis(m - 1).deriv().roots()))
    x = np.concatenate(([-1.0], inner, [1.0]))
    x = 0.5 * (x - x[::-1])
    w = 2 / (m * (m - 1) * np.polynomial.legendre.legval(x, [0] * (m - 1) + [1]) ** 2)
    nodes = [[x[i] for i in q] + [math.prod(w[i] for i in q)] for q in itertools.product(range(m), repeat=4)]
    return {"nodes": nodes}


def nnls_start(prob, rng, count):
    """Large start: non negative least squares over random candidate orbits (volume and facet masses)."""
    from scipy.optimize import nnls
    nv = prob.vol.size
    pool = []
    columns = []
    for k in prob.kinds:
        for _ in range(1 if k.n == 0 or (not prob.box and k.n == 1) else count * k.n):
            t = np.array([rng.random() for _ in range(k.n)])
            q = np.concatenate((t, [1.0, 1.0] if k.boundary else [1.0]))
            F, J = prob.evaluate([k], q)
            F[0] += 1
            F[nv] += 1
            vol = F.copy()
            vol[nv:] = 0
            if not k.boundary:
                vol = F - np.eye(len(F))[0] * 0
                vol[nv:] = 0
            columns.append(vol)
            pool.append((k, t, False))
            if k.boundary:
                fac = F.copy()
                fac[:nv] = 0
                columns.append(fac)
                pool.append((k, t, True))
    A = np.array(columns).T
    b = np.zeros(len(A))
    b[0] = b[nv] = 1
    mass, _ = nnls(A, b, maxiter=20 * len(b) + 2000)
    chosen = {}
    for (k, t, facet), m in zip(pool, mass):
        if m > 0:
            entry = chosen.setdefault((k.key, tuple(t)), [k, t, 1e-6, 1e-6])
            entry[3 if facet else 2] = max(m, 1e-6)
    orbits = [e[0] for e in chosen.values()]
    x = np.concatenate([np.concatenate((e[1], e[2:] if e[0].boundary else e[2:3])) for e in chosen.values()])
    x, r = prob.solve(orbits, x, 400)
    return orbits, x, r


def lp_start(prob, rng, count, rounds=4, elite=()):
    """Sparse start: reweighted linear programme over random candidate orbits, cost growing with the orbit size."""
    from scipy.optimize import linprog
    nv = prob.vol.size
    pool, columns = [], []
    candidates = [(k, np.array([rng.random() for _ in range(k.n)])) for k in prob.kinds
                  for _ in range(1 if k.n == 0 or (not prob.box and k.n == 1) else count * k.n)]
    # orbits of earlier good solutions, exact and perturbed, compete with the random ones
    for orbits, x in elite:
        for k, p in split(orbits, x):
            if k.n == 0:
                continue
            candidates.append((k, p[:k.n].copy()))
            for scale in (0.003, 0.02):
                candidates.append((k, np.clip([a + rng.gauss(0, scale) for a in p[:k.n]], 0, 1)))
    for k, t in candidates:
            q = np.concatenate((t, [1.0, 1.0] if k.boundary else [1.0]))
            F, _ = prob.evaluate([k], q, False)
            F[0] += 1
            F[nv] += 1
            vol = F.copy()
            vol[nv:] = 0
            columns.append(vol)
            pool.append((k, t, False, len(pool)))
            if k.boundary:
                fac = F.copy()
                fac[:nv] = 0
                columns.append(fac)
                pool.append((k, t, True, len(pool) - 1))
    A = np.array(columns).T
    b = np.zeros(len(A))
    b[0] = b[nv] = 1
    power = rng.uniform(0.6, 1.1)
    size = np.array([k.size * (0.2 if facet else 1.0) for k, _, facet, _ in pool])
    cost = size ** power * np.array([0.3 + rng.random() for _ in pool])
    mass = None
    for it in range(rounds):
        res = linprog(cost, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
        if res.status != 0:
            break
        mass = res.x
        owner = np.array([p[3] for p in pool])
        orbit_mass = np.bincount(owner, mass, len(pool))[owner]
        cost = size / (orbit_mass + 2e-3)
    if mass is None:
        return [], np.zeros(0), 1.0
    chosen = {}
    for (k, t, facet, own), m in zip(pool, mass):
        if m > 1e-11:
            entry = chosen.setdefault(own, [k, t, 1e-6, 1e-6])
            entry[3 if facet else 2] = max(m, 1e-6)
    orbits = [e[0] for e in chosen.values()]
    x = np.concatenate([np.concatenate((e[1], e[2:] if e[0].boundary else e[2:3])) for e in chosen.values()])
    x, r = prob.solve(orbits, x, 400)
    return orbits, x, r


def load(prob, path):
    """Recover orbits and masses from a stored rule (facet masses from a least squares fit)."""
    if path == "lobatto":
        rule = lobatto_product(prob.degree)
    else:
        rule = json.load(open(path))
    volume = 16.0 if prob.box else 1.0 / 24
    groups = {}
    for row in rule["nodes"]:
        c, w = row[:4], row[4]
        if prob.box:
            v = [abs(a) for a in c]
        else:
            v = c + [1 - sum(c)]
        key = tuple(np.round(sorted(v), 9))
        groups.setdefault(key, [sorted(v), 0.0])
        groups[key][1] += w / volume
    orbits, x = [], []
    for v, mass in groups.values():
        v = [0.0 if a < 1e-9 else 1.0 if prob.box and a > 1 - 1e-9 else a for a in v]
        z = sum(a == 0 for a in v)
        o = sum(a == 1 for a in v) if prob.box else 0
        cls = []
        for a in v:
            if a == 0 or (prob.box and a == 1):
                continue
            if cls and abs(cls[-1][1] - a) < 1e-8:
                cls[-1][0] += 1
            else:
                cls.append([1, a])
        k = prob.kmap[(z, o, tuple(sorted(m for m, _ in cls)))]
        pool = list(cls)
        for m in k.free:
            for c in pool:
                if c[0] == m:
                    x.append(c[1])
                    pool.remove(c)
                    break
        orbits.append(k)
        x.append(mass)
        if k.boundary:
            x.append(0.3 * mass)
    x, r = prob.solve(orbits, np.array(x), 400)
    return orbits, x, r


def expand(prob, orbits, x):
    volume = 16.0 if prob.box else 1.0 / 24
    nodes, weights = [], []
    for k, p in split(orbits, x):
        if prob.box:
            v = k.fixed + k.E @ p[:k.n]
        else:
            u = k.E @ p[:k.n]
            v = u / u.sum()
        points = sorted(set(itertools.permutations(v.tolist())))
        if prob.box:
            full = set()
            for row in points:
                full.update(itertools.product(*((-c, c) if c else (0.0,) for c in row)))
            points = sorted(full)
        else:
            points = [row[:4] for row in points]
        for row in points:
            nodes.append(list(row))
            weights.append(volume * p[k.n] / len(points))
    return np.array(nodes), np.array(weights)


def polish(prob, orbits, x, steps=8, bits=300):
    """Newton (minimum norm) in high precision on elementary symmetric invariants of the pentatope; None if not a true solution."""
    import flint
    n = prob.degree
    old = flint.ctx.prec
    flint.ctx.prec = bits
    try:
        def exps(slots, degree):
            return [e for e in itertools.product(*(range(degree // k + 1) for k in range(2, slots + 1)))
                    if sum(k * a for k, a in zip(range(2, slots + 1), e)) <= degree]

        def elementary(v):
            e = [flint.arb(1)] + [flint.arb(0)] * len(v)
            for t in v:
                for i in range(len(v), 0, -1):
                    e[i] += e[i - 1] * t
            return e

        def integrals(slots, ex):
            fact = [math.factorial(i) for i in range(2 * n + 16)]
            gens = []
            for k in range(2, slots + 1):
                gens.append([tuple(1 if i in s else 0 for i in range(slots)) for s in itertools.combinations(range(slots), k)])
            polys = {tuple([0] * (slots - 1)): {tuple([0] * slots): 1}}

            def poly(t):
                if t not in polys:
                    i = next(i for i in range(slots - 1) if t[i])
                    base = poly(t[:i] + (t[i] - 1,) + t[i + 1:])
                    res = {}
                    for a, c in base.items():
                        for b in gens[i]:
                            key = tuple(u + v for u, v in zip(a, b))
                            res[key] = res.get(key, 0) + c
                    polys[t] = res
                return polys[t]

            out = []
            for t in ex:
                num = {}
                for a, c in poly(t).items():
                    d = sum(a)
                    num[d] = num.get(d, 0) + c * math.prod(fact[i] for i in a)
                total = sum(flint.fmpq(v * fact[slots - 1], fact[d + slots - 1]) for d, v in num.items())
                out.append(flint.arb(total))
            return out

        vex, fex = exps(5, n), exps(4, 2 * ((n + 1) // 2))
        vi, fi = integrals(5, vex), integrals(4, fex)
        nv, nf = len(vex), len(fex)

        def values(v, ex):
            e = elementary(v)[2:]
            pw = [[flint.arb(1)] for _ in e]
            for i, t in enumerate(e):
                for _ in range(n // 2 + 1):
                    pw[i].append(pw[i][-1] * t)
            return [math.prod((pw[i][a] for i, a in enumerate(t)), start=flint.arb(1)) for t in ex]

        z = [flint.arb(float(a)) for a in x]
        h = flint.arb(1) / flint.arb(2) ** (bits // 2)
        for it in range(steps):
            F = [-a for a in vi] + [-a for a in fi]
            columns = []
            pos = 0
            for k in orbits:
                t = z[pos:pos + k.n]
                mass = z[pos + k.n]

                def point(t):
                    u = [t[j] if j >= 0 else flint.arb(0) for j in k.idx.tolist()]
                    s = sum(u, flint.arb(0))
                    return [a / s for a in u]

                v = point(t)
                f = values(v, vex)
                f2 = values([v[i] for i in k.keep], fex) if k.boundary else None
                fm = z[pos + k.n + 1] if k.boundary else None
                for r in range(nv):
                    F[r] += mass * f[r]
                if k.boundary:
                    for r in range(nf):
                        F[nv + r] += fm * f2[r]
                for j in range(k.n):
                    tj = list(t)
                    tj[j] += h
                    vj = point(tj)
                    col = [mass * (a - b) / h for a, b in zip(values(vj, vex), f)]
                    if k.boundary:
                        col += [fm * (a - b) / h for a, b in zip(values([vj[i] for i in k.keep], fex), f2)]
                    else:
                        col += [flint.arb(0)] * nf
                    columns.append(col)
                columns.append(f + [flint.arb(0)] * nf)
                if k.boundary:
                    columns.append([flint.arb(0)] * nv + f2)
                pos += k.n + (2 if k.boundary else 1)
            res = max(float(abs(a).mid()) for a in F)
            print(f"    polish {it}: {res:.1e}", flush=True)
            if res < 1e-30:
                out = np.array([float(a.mid()) for a in z])
                lo, hi = prob.bounds(orbits)
                return out if (out >= 0).all() and (out <= hi).all() else None
            scale = [max(flint.arb(1) / 10 ** 40, sum((col[r] * col[r] for col in columns), flint.arb(0)).sqrt()).mid() for r in range(nv + nf)]
            J = flint.arb_mat([[(col[r] / scale[r]).mid() for col in columns] for r in range(nv + nf)])
            M = J * J.transpose()
            for r in range(nv + nf):
                M[r, r] += flint.arb(1) / 10 ** 50
            b = flint.arb_mat([[(F[r] / scale[r]).mid()] for r in range(nv + nf)])
            y = M.mid().solve(b, algorithm="approx")
            step = J.transpose() * y
            z = [(a - step[i, 0]).mid() for i, a in enumerate(z)]
        return None
    finally:
        flint.ctx.prec = old


def distinct(nodes):
    a = np.round(nodes, 6)
    return len(np.unique(a, axis=0)) == len(a)


def write(prob, orbits, x, out, seed, command):
    import boundary_check as bc
    from rule_io import write_rule
    if not prob.box and prob.degree >= 13:
        x = polish(prob, orbits, x)
        if x is None:
            return None
    nodes, weights = expand(prob, orbits, x)
    n = prob.degree
    if not distinct(nodes):
        return None
    if not bc.is_boundary_collocated(prob.domain, nodes, weights, n, "full"):
        return None
    sym = "C4" if prob.box else "T4"
    ident = f"CA-{sym}-{n:02d}-{len(nodes)}-PI-SBP"
    rule = dict(id=ident, domain=prob.domain, family="boundary_collocated", degree=n, dimension=4,
                points=len(nodes), quality="PI", origin="found", symmetry="full", status="proposed",
                nodes=nodes.tolist(), weights=weights.tolist(),
                method="Projected Levenberg-Marquardt on fully symmetric orbits with volume and facet masses, "
                       "followed by greedy orbit elimination and orbit specialisation."
                       + ("" if prob.box or n < 13 else " Newton polish in 300 bit arithmetic."),
                reproduce=dict(script="code/collocated_4d_lm.py", seed=seed, command=command))
    d = Path(out) / "atlas/sym/boundary_collocated" / prob.domain
    d.mkdir(parents=True, exist_ok=True)
    write_rule(d / (ident + ".json"), rule)
    return ident


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("domain", choices=["tesseract", "pentatope"])
    ap.add_argument("--degrees", nargs="+", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=60, help="per degree")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--best", nargs="*", type=int, help="node count to beat, per degree")
    ap.add_argument("--factor", type=float, default=1.3, help="unknowns per equation of the start")
    ap.add_argument("--out", required=True)
    ap.add_argument("--explore", type=float, default=0.3, help="fraction of time for random starts")
    ap.add_argument("--stall", type=int, default=600)
    ap.add_argument("--init", nargs="*", help="rule files to start from, per degree")
    ap.add_argument("--ruin", action="store_true", help="repeatedly add random orbits to a solution and eliminate again")
    ap.add_argument("--restart", action="store_true", help="repeat the randomised elimination from the init rule")
    ap.add_argument("--candidates", type=int, default=300, help="random candidate orbits per free parameter for --init nnls")
    args = ap.parse_args()
    for di, n in enumerate(args.degrees):
        prob = Problem(args.domain, n)
        rng = random.Random(args.seed * 1000 + n)
        best = args.best[di] if args.best else 10 ** 9
        deadline = time.time() + args.seconds
        starts = solved = 0
        lowest = 10 ** 9
        command = (f"python code/collocated_4d_lm.py {args.domain} --degrees {n} --seed {args.seed} "
                   f"--seconds {args.seconds:g} --factor {args.factor:g} --out results")
        if args.init:
            command += f" --init {args.init[di]}"
            previous = None
            if args.init[di] in ("nnls", "lp"):
                command += f" --candidates {args.candidates}"
            if args.init[di] not in ("lobatto", "nnls", "lp"):
                previous = json.load(open(args.init[di])).get("reproduce", {}).get("command")
            if args.ruin:
                command += " --ruin"
            if args.restart:
                command += " --restart"
            if previous:
                command = previous + " && " + command
        print(f"degree {n}: equations {prob.vol.size}+{prob.fac.size}", flush=True)
        pool = []
        elite = []
        current = None
        stall = 0
        if args.init and args.init[di] not in ("nnls", "lp"):
            orbits, x, r = load(prob, args.init[di])
            print(f"  loaded residual {r:.2e} nodes {nodes_of(orbits)}", flush=True)
            if r < prob.tol:
                current = reduce(prob, orbits, x, rng, deadline)
                # Initial reduction can consume the entire budget. Save it before
                # a randomized restart replaces the support or the deadline exits.
                lowest = nodes_of(current[0])
                pool.append((lowest, 0, *current))
                if lowest < min(best, nodes_of(orbits)):
                    ident = write(prob, *current, args.out, args.seed, command)
                    if ident:
                        best = lowest
                        print(f"  {ident} after initial reduction", flush=True)
        explore = time.time() + args.seconds * (0.0 if current else args.explore)
        while time.time() < deadline:
            if args.init and args.init[di] in ("nnls", "lp"):
                starts += 1
                if args.init[di] == "nnls":
                    orbits, x, r = nnls_start(prob, rng, args.candidates)
                else:
                    use = [e[1:] for e in elite if rng.random() < 0.6] if starts % 3 else []
                    orbits, x, r = lp_start(prob, rng, args.candidates, elite=use)
                if r > prob.tol:
                    print(f"    nnls residual {r:.1e}", flush=True)
                    continue
                solved += 1
                print(f"    start {nodes_of(orbits)}", flush=True)
                orbits, x = reduce(prob, orbits, x, rng, deadline)
                print(f"    reduced {nodes_of(orbits)}", flush=True)
                elite.append((nodes_of(orbits), orbits, x))
                elite = sorted(elite, key=lambda e: e[0])[:8]
            elif args.restart and args.init:
                starts += 1
                orbits, x, _ = load(prob, args.init[di])
                orbits, x = reduce(prob, orbits, x, rng, deadline)
                print(f"    restart {nodes_of(orbits)}", flush=True)
            elif args.ruin and current is not None:
                orbits, x = enlarge(prob, *current, rng)
                x, r = prob.solve(orbits, x, 200)
                stall += 1
                if r > prob.tol:
                    continue
                solved += 1
                orbits, x = reduce(prob, orbits, x, rng, deadline)
                N = nodes_of(orbits)
                if N <= nodes_of(current[0]):
                    if N < nodes_of(current[0]):
                        stall = 0
                        pool.append((N, starts + solved, orbits, x))
                        pool = sorted(pool, key=lambda t: t[:2])[:6]
                    current = (orbits, x)
                elif stall > args.stall and pool:
                    stall = 0
                    current = rng.choice(pool)[2:]
            elif current is None or time.time() < explore:
                starts += 1
                orbits, x = random_start(prob, rng, args.factor * rng.uniform(0.85, 1.4))
                x, r = prob.solve(orbits, x, 120)
                if r > prob.tol:
                    continue
                solved += 1
                if nodes_of(orbits) > 6 * min(best, lowest):
                    continue
                orbits, x = reduce(prob, orbits, x, rng, deadline)
                pool.append((nodes_of(orbits), starts, orbits, x))
                pool = sorted(pool, key=lambda t: t[:2])[:6]
                current = (pool[0][2], pool[0][3])
            else:
                orbits, x = mutate(prob, *current, rng)
                x, r = prob.solve(orbits, x, 100)
                stall += 1
                if r > prob.tol:
                    if stall > args.stall:
                        stall = 0
                        current = rng.choice(pool)[2:] if pool and rng.random() < 0.7 else None
                    continue
                solved += 1
                if nodes_of(orbits) > nodes_of(current[0]) + 40:
                    continue
                orbits, x = reduce(prob, orbits, x, rng, deadline)
                if nodes_of(orbits) <= nodes_of(current[0]):
                    if nodes_of(orbits) < nodes_of(current[0]):
                        stall = 0
                        pool.append((nodes_of(orbits), starts + solved, orbits, x))
                        pool = sorted(pool, key=lambda t: t[:2])[:6]
                    current = (orbits, x)
            N = nodes_of(orbits)
            lowest = min(lowest, N)
            if N < best:
                ident = write(prob, orbits, x, args.out, args.seed, command)
                if ident:
                    best = N
                    print(f"  {ident} t={time.time() - deadline + args.seconds:.0f}", flush=True)
        print(f"degree {n}: starts {starts} solved {solved} lowest {lowest} best {best}", flush=True)


if __name__ == "__main__":
    main()
