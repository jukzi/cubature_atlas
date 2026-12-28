"""Node elimination for positive interior cubature rules on the square pyramid.

Starts from a stored PI rule and removes nodes one symmetry orbit at a time, keeping all weights positive, all nodes
strictly inside and the chosen symmetry group:

    C4v  full symmetry (orbits of 1, 4 and 8 nodes), for the family minimal_fully_symmetric
    C4   rotations by 90 degrees only (1 and 4 nodes) and
    C2   rotation by 180 degrees only (1 and 2 nodes), for the minimal point count family

A start rule of a larger group or a higher degree is fine: it is exact for the target degree too.

    OPENBLAS_NUM_THREADS=1 python code/pyramid_elim.py START.json --degree 31 --group C4v --out results --seed 1

Method
  - Unknowns: per orbit u = x/(1-z), v = y/(1-z), z and the weight. In these coordinates the domain is the box
    |u| <= 1, |v| <= 1, 0 <= z <= 1 and the orthogonal basis is a product,
    P_i(u) P_j(v) (1-z)^(i+j) P_k^(2i+2j+2,0)(2z-1). Only the invariant combinations are used as equations.
  - Affine scaling: every unknown is scaled by its distance to its bound (a weight by itself). The damped
    minimum-norm step in the scaled unknowns, cut at a fraction of the way to the boundary, keeps the iterates strictly
    inside, so neither a penalty nor a map with a flat boundary is needed.
  - Choice of the orbit: at an exact rule the shortest scaled null-space step that brings a weight to 0 has the length
    1/sqrt(P_oo), P the null-space projector. The same formula gives the cost of moving an orbit onto a mirror plane
    (8 -> 4 nodes) or, with --moves axis, onto the axis (-> 1 node), which costs fewer unknowns per removed node.
    Without the axis moves whole orbits can collapse onto the axis: the rule then has coinciding nodes and a nearly
    singular Jacobian, and its interval proof fails.
  - After the step the orbit is deleted (or replaced) and the equations are solved again. If the best candidates fail,
    a random null-space move of the current rule gives a new start (--kicks).
"""
import argparse
import math
import os
from pathlib import Path
import shlex
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from atlas_kernels import compiled, legendre as legendre_tables
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas
from atlas_symmetry import rule_symmetry_key
from rule_io import load_rule, write_rule

# orbit types: C axis, A mirror plane v = 0, D mirror plane u = v, G general
FREE = {"C": (2,), "A": (0, 2), "D": (0, 2), "G": (0, 1, 2)}
SIZE = {"C4v": dict(C=1, A=4, D=4, G=8), "C4": dict(C=1, G=4), "C2": dict(C=1, G=2)}
FAMILY = {"C4v": ("minimal_fully_symmetric", "MSYM"), "C4": ("minimal_pointcount_for_degree_n_PI", "MPC"),
          "C2": ("minimal_pointcount_for_degree_n_PI", "MPC")}


def _vertical_jacobi(z, n, R, D):
    for m in range(0, n + 1, 2):
        a = 2.0 * m + 2.0
        for p in range(len(z)):
            t = 2 * z[p] - 1
            q = (1 - z[p]) ** m
            dq = -m * (1 - z[p]) ** (m - 1) if m else 0.0
            p0, d0 = 1.0, 0.0
            R[m, 0, p], D[m, 0, p] = q, dq
            if n - m < 1:
                continue
            p1, d1 = (a + 2) / 2 * t + a / 2, a + 2
            R[m, 1, p], D[m, 1, p] = q * p1, dq * p1 + q * d1
            for k in range(2, n - m + 1):
                c = 2 * k + a
                a1 = 2 * k * (k + a) * (c - 2)
                a2 = (c - 1) * a * a
                a3 = (c - 2) * (c - 1) * c
                a4 = 2 * (k + a - 1) * (k - 1) * c
                p0, p1, d0, d1 = (p1, ((a2 + a3 * t) * p1 - a4 * p0) / a1,
                                  d1, ((a2 + a3 * t) * d1 + 2 * a3 * p1 - a4 * d0) / a1)
                R[m, k, p] = q * p1
                D[m, k, p] = dq * p1 + q * d1


def _basis_products(Pu, Pv, Du, Dv, R, DR, I, J, K, norm, signs, swap, values, grads, grad):
    for row in range(len(I)):
        i, j, k = I[row], J[row], K[row]
        for p in range(values.shape[1]):
            r = R[i+j, k, p] * norm[row]
            h = Pu[i, p] * Pv[j, p]
            if swap:
                h += signs[row] * Pu[j, p] * Pv[i, p]
            values[row, p] = h * r
            if not grad:
                continue
            hu = Du[i, p] * Pv[j, p]
            hv = Pu[i, p] * Dv[j, p]
            if swap:
                hu += signs[row] * Du[j, p] * Pv[i, p]
                hv += signs[row] * Pu[j, p] * Dv[i, p]
            grads[0, row, p] = hu * r
            grads[1, row, p] = hv * r
            grads[2, row, p] = h * DR[i+j, k, p] * norm[row]


_vertical_fast = compiled(_vertical_jacobi)
_basis_products_fast = compiled(_basis_products)


class Basis:
    """Orthonormal invariant polynomials of degree <= n and their gradients in (u, v, z)."""

    def __init__(self, n, group):
        self.n = n
        self.swap = group != "C2"
        rows = []
        for i in range(n + 1):
            for j in range(n + 1 - i):
                if (i + j) % 2 or (group == "C4v" and i % 2):
                    continue
                if self.swap and (j > i or (i == j and i % 2)):
                    continue
                for k in range(n - i - j + 1):
                    rows.append((i, j, k))
        self.i, self.j, self.k = np.array(rows).T
        m = self.i + self.j
        norm = np.sqrt((2 * self.i + 1) * (2 * self.j + 1) * (2 * m + 2 * self.k + 3) / 4.0)
        if self.swap:
            norm = np.where(self.i == self.j, norm / 2, norm / math.sqrt(2))
        self.norm = norm[:, None]
        self.sign = np.where(self.i % 2 == 1, -1.0, 1.0)[:, None]
        self.rhs = np.zeros(len(rows))
        first = np.flatnonzero((m == 0) & (self.k == 0))[0]
        self.first = first
        self.rhs[first] = 4.0 / 3.0 * self.norm[first, 0] * (2 if self.swap else 1)

    def legendre(self, t):
        return legendre_tables(t, self.n, stable=True)

    def vertical(self, z):
        """R[m, k] = (1-z)^m P_k^(2m+2,0)(2z-1) and its derivative in z."""
        n = self.n
        R = np.zeros((n + 1, n + 1, len(z)))
        D = np.zeros_like(R)
        if _vertical_fast is not None and len(z):
            _vertical_fast(z, n, R, D)
            return R, D
        t = 2 * z - 1
        for m in range(0, n + 1, 2):
            a = 2.0 * m + 2
            q = (1 - z) ** m
            dq = -m * (1 - z) ** (m - 1) if m else np.zeros_like(z)
            p0, d0 = np.ones_like(z), np.zeros_like(z)
            R[m, 0], D[m, 0] = q, dq
            if n - m < 1:
                continue
            p1, d1 = (a + 2) / 2 * t + a / 2, np.full_like(z, a + 2)
            R[m, 1], D[m, 1] = q * p1, dq * p1 + q * d1
            for k in range(2, n - m + 1):
                c = 2 * k + a
                a1 = 2 * k * (k + a) * (c - 2)
                a2 = (c - 1) * a * a
                a3 = (c - 2) * (c - 1) * c
                a4 = 2 * (k + a - 1) * (k - 1) * c
                p0, p1, d0, d1 = (p1, ((a2 + a3 * t) * p1 - a4 * p0) / a1,
                                  d1, ((a2 + a3 * t) * d1 + 2 * a3 * p1 - a4 * d0) / a1)
                R[m, k], D[m, k] = q * p1, dq * p1 + q * d1
        return R, D

    def __call__(self, X, grad=True):
        Pu, Du = self.legendre(X[:, 0])
        Pv, Dv = self.legendre(X[:, 1])
        R, DR = self.vertical(X[:, 2])
        i, j, k = self.i, self.j, self.k
        if _basis_products_fast is not None and len(X):
            values = np.empty((len(i), len(X)), dtype=float)
            gradients = np.empty((3, len(i), len(X))) if grad else np.empty((0, 0, 0))
            _basis_products_fast(Pu, Pv, Du, Dv, R, DR, i, j, k,
                                 self.norm[:, 0], self.sign[:, 0], self.swap, values, gradients, grad)
            return (values, tuple(gradients)) if grad else values
        r = R[i + j, k] * self.norm
        h = Pu[i] * Pv[j]
        if self.swap:
            h = h + self.sign * Pu[j] * Pv[i]
        if not grad:
            return h * r
        hu, hv = Du[i] * Pv[j], Pu[i] * Dv[j]
        if self.swap:
            hu = hu + self.sign * Du[j] * Pv[i]
            hv = hv + self.sign * Pu[j] * Dv[i]
        return h * r, (hu * r, hv * r, h * DR[i + j, k] * self.norm)


class Rule:
    """Orbits: type, representative (u, v, z) and weight per node."""

    def __init__(self, group, typ, X, w):
        self.group = group
        self.typ = list(typ)
        self.X = np.array(X, dtype=float).reshape(-1, 3)
        self.w = np.array(w, dtype=float)

    def copy(self):
        return Rule(self.group, self.typ, self.X.copy(), self.w.copy())

    def size(self):
        return np.array([SIZE[self.group][t] for t in self.typ], dtype=float)

    def points(self):
        return int(self.size().sum())

    def layout(self):
        """Lists of (orbit, coordinate) of the free unknowns; coordinate 3 is the weight."""
        return [(o, c) for o, t in enumerate(self.typ) for c in FREE[t] + (3,)]

    def drop(self, o):
        keep = [p for p in range(len(self.typ)) if p != o]
        return Rule(self.group, [self.typ[p] for p in keep], self.X[keep], self.w[keep])

    def nodes(self):
        out = []
        for t, (u, v, z), w in zip(self.typ, self.X, self.w):
            s = 1 - z
            if self.group == "C2":
                im = [(u, v), (-u, -v)]
            else:
                im = [(u, v), (-v, u), (-u, -v), (v, -u)]
                if self.group == "C4v" and t == "G":
                    im += [(v, u), (-u, v), (-v, -u), (u, -v)]
            if t == "C":
                im = [(0.0, 0.0)]
            out += [[a * s + 0.0, b * s + 0.0, z, w] for a, b in im]
        return out


def from_nodes(nodes, group, tol=1e-9):
    A = np.array(nodes, dtype=float)
    typ, X, W = [], [], []
    used = np.zeros(len(A), dtype=bool)
    for p in range(len(A)):
        if used[p]:
            continue
        x, y, z, w = A[p]
        if group == "C2":
            im = [(x, y), (-x, -y)]
        else:
            im = [(x, y), (-y, x), (-x, -y), (y, -x)]
            if group == "C4v":
                im += [(y, x), (-x, y), (-y, -x), (x, -y)]
        idx = set()
        for a, b in im:
            d = np.maximum(np.maximum(np.abs(A[:, 0] - a), np.abs(A[:, 1] - b)), np.abs(A[:, 2] - z))
            q = int(np.argmin(d))
            if d[q] > tol or abs(A[q, 3] - w) > tol:
                raise ValueError("the start rule does not have the symmetry " + group)
            idx.add(q)
        used[list(idx)] = True
        u, v = x / (1 - z), y / (1 - z)
        if len(idx) == 1:
            t, u, v = "C", 0.0, 0.0
        elif group == "C4v" and len(idx) == 4:
            t, u, v = ("A", max(abs(u), abs(v)), 0.0) if min(abs(u), abs(v)) < 1e-8 else ("D", abs(u), abs(u))
        else:
            t = "G"
        typ.append(t)
        X.append((u, v, z))
        W.append(w)
    return Rule(group, typ, X, W)


class Solver:
    def __init__(self, degree, group, margin):
        self.basis = Basis(degree, group)
        self.margin = margin
        self.M = len(self.basis.rhs)

    def residual(self, r):
        return self.basis(r.X, False) @ (r.size() * r.w) - self.basis.rhs

    def system(self, r):
        f, g = self.basis(r.X)
        sz = r.size()
        res = f @ (sz * r.w) - self.basis.rhs
        lay = r.layout()
        J = np.empty((self.M, len(lay)))
        orb = np.array([o for o, c in lay])
        co = np.array([c for o, c in lay])
        typ = np.array(r.typ)[orb]
        sw = (sz * r.w)[orb]
        for c in range(3):
            s = co == c
            J[:, s] = g[c][:, orb[s]] * sw[s]
        s = (co == 0) & (typ == "D")
        J[:, s] += g[1][:, orb[s]] * sw[s]
        s = co == 3
        J[:, s] = f[:, orb[s]] * sz[orb[s]]
        return res, J, orb, co

    def scale(self, r, orb, co):
        """Distance of every unknown to its bound, at most 0.3; a weight is scaled by itself."""
        X = r.X[orb, np.minimum(co, 2)]
        m = self.margin
        side = np.where(co == 2, np.minimum(X, 1 - X) - m, 1 - np.abs(X) - m)
        return np.where(co == 3, r.w[orb], np.clip(side, 1e-12, 0.3))

    def apply(self, r, orb, co, dy, D):
        """Move by D*dy, cut at 90 % of the way to the nearest bound (relative step -0.9 in a scaled unknown)."""
        worst = 0.0
        X = r.X[orb, np.minimum(co, 2)]
        d = D * dy
        with np.errstate(divide="ignore", invalid="ignore"):
            m = self.margin
            hi = np.where(co == 3, np.inf, 1 - m - X)
            lo = np.where(co == 3, r.w[orb], np.where(co == 2, X - m, 1 - m + X))
            frac = np.where(d > 0, d / np.maximum(hi, 1e-300), -d / np.maximum(lo, 1e-300))
        worst = float(np.max(frac))
        t = min(1.0, 0.9 / worst) if worst > 0 else 1.0
        q = r.copy()
        s = co == 3
        q.w[orb[s]] += t * d[s]
        for c in range(3):
            s = co == c
            q.X[orb[s], c] += t * d[s]
        for o, ty in enumerate(q.typ):
            if ty == "D":
                q.X[o, 1] = q.X[o, 0]
        return q, t

    def solve(self, r, steps, tol=2e-15, stall=12):
        """Damped minimum-norm Gauss-Newton in the scaled unknowns. Returns (rule, max residual)."""
        lam = 1e-3
        res, J, orb, co = self.system(r)
        val = float(np.linalg.norm(res))
        hist = [val]
        for it in range(steps):
            if np.max(np.abs(res)) < tol:
                break
            D = self.scale(r, orb, co)
            A = J * D
            H = A @ A.T
            tr = float(np.mean(np.diag(H)))
            ok = False
            for _ in range(8):
                K = H.copy()
                K[np.diag_indices_from(K)] += (lam * min(1.0, val) + 1e-15) * tr
                try:
                    dy = -A.T @ cho_solve(cho_factor(K, lower=True, overwrite_a=True, check_finite=False), res,
                                          check_finite=False)
                except LinAlgError:
                    lam = max(lam, 1e-10) * 10
                    continue
                q, t = self.apply(r, orb, co, dy, D)
                rq = self.residual(q)
                vq = float(np.linalg.norm(rq))
                if vq < val:
                    ok = True
                    lam = max(lam / (6 if t == 1 else 1.5), 1e-12)
                    break
                lam *= 6
            if not ok:
                break
            r, val = q, vq
            hist.append(val)
            if val > 1e-9 and len(hist) > stall and hist[-1] > 0.5 * hist[-1 - stall]:
                break
            res, J, orb, co = self.system(r)
        return r, float(np.max(np.abs(self.residual(r))))

    def candidates(self, r, moves):
        """Removals and demotions of an exact rule: (cost, removed nodes, lost unknowns, orbit, new type, step)."""
        res, J, orb, co = self.system(r)
        D = self.scale(r, orb, co)
        A = J * D
        H = A @ A.T
        H[np.diag_indices_from(H)] += 1e-13 * np.mean(np.diag(H))
        F = cho_factor(H, lower=True, overwrite_a=True, check_finite=False)
        at = {(o, c): p for p, (o, c) in enumerate(zip(orb, co))}
        size = SIZE[r.group]
        fun = []
        for o, t in enumerate(r.typ):
            fun.append((o, None, {at[o, 3]: D[at[o, 3]]}, -r.w[o], size[t]))
            u, v = r.X[o, 0], r.X[o, 1]
            if moves == "axis" and t != "C":
                rho = max(math.hypot(u, v), 1e-300)
                pull = {at[o, c]: D[at[o, c]] * x / rho for c, x in ((0, u), (1, v)) if (o, c) in at}
                # on the diagonal the step in u moves v too, so u alone is the whole distance
                far = u if t == "D" else rho
                if t == "D":
                    pull = {at[o, 0]: D[at[o, 0]]}
                fun.append((o, "C", pull, -far, size[t] - 1))
            if t != "G" or moves == "delete" or r.group != "C4v":
                continue
            pu, pv = at[o, 0], at[o, 1]
            small, big = (pu, pv) if abs(u) < abs(v) else (pv, pu)
            val = min((u, v), key=abs)
            fun.append((o, "A", {small: D[small]}, -val, 4))
            s = 1.0 if u * v >= 0 else -1.0
            fun.append((o, "D", {pu: D[pu], pv: -s * D[pv]}, -(u - s * v), 4))
        B = np.zeros((len(orb), len(fun)))
        for p, (_, _, f, _, _) in enumerate(fun):
            for a, b in f.items():
                B[a, p] = b
        PB = B - A.T @ cho_solve(F, A @ B, check_finite=False)
        out = []
        for p, (o, new, f, target, gain) in enumerate(fun):
            g = float(B[:, p] @ PB[:, p])
            if g <= 1e-12:
                cost, step = 1e6 * abs(target), np.zeros(len(orb))
            else:
                cost, step = abs(target) / math.sqrt(g), PB[:, p] * (target / g)
            lost = len(FREE[r.typ[o]]) + 1 - (len(FREE[new]) + 1 if new else 0)
            out.append((cost, gain, lost, o, new, step))

        def joint(sel):
            """Shortest step that brings the targets of several candidates to 0 together."""
            G = B[:, sel].T @ PB[:, sel]
            G[np.diag_indices_from(G)] += 1e-9
            return PB[:, sel] @ np.linalg.solve(G, np.array([fun[p][3] for p in sel]))

        return out, orb, co, D, joint


def demote(r, o, new):
    q = r.copy()
    u, v, z = q.X[o]
    if new == "C":
        q.X[o] = (0.0, 0.0, z)
    elif new == "A":
        q.X[o] = (max(abs(u), abs(v)), 0.0, z)
    else:
        a = (abs(u) + abs(v)) / 2
        q.X[o] = (a, a, z)
    q.typ[o] = new
    return q


def eliminate(start, solver, args, rng, log, save):
    t0 = time.time()
    left = lambda: args.time_limit - (time.time() - t0)
    # nodes of the start closer to a face than the margin would block every step
    m = 10 * args.margin
    start.X[:, :2] = np.clip(start.X[:, :2], -1 + m, 1 - m)
    start.X[:, 2] = np.clip(start.X[:, 2], m, 1 - m)
    r, val = solver.solve(start, 60)
    if val > args.tol:
        raise SystemExit("the start rule could not be polished: residual %.1e" % val)
    best = r
    save(best)
    kicks = 0
    while left() > 0:
        n0 = r.points()
        dof = len(r.layout())
        surplus = dof - solver.M
        cand, orb, co, D, joint = solver.candidates(r, args.moves)
        order = []
        for p, (cost, gain, lost, o, new, step) in enumerate(cand):
            if surplus - lost < args.min_surplus:
                continue
            # scarce unknowns count more and more as the surplus shrinks
            price = lost / max(surplus, 1) if surplus < args.scarce * solver.M else 0.0
            score = math.log(cost + 1e-12) - args.yield_power * math.log(gain) + args.price * price
            order.append((score + args.jitter * rng.normal(), cost, gain, lost, o, new, step, p))
        order.sort(key=lambda c: c[0])
        done = False
        # several orbits at once while many unknowns are spare; halved after a failure
        size = min(args.batch, int((surplus - args.scarce * solver.M) / 8))
        while size > 1 and left() > 0:
            sel = {}
            for c in order:
                if c[4] not in sel and len(sel) < size:
                    sel[c[4]] = c
            q, _ = solver.apply(r, orb, co, joint([c[7] for c in sel.values()]), D)
            for o in sorted(sel, reverse=True):
                q = q.drop(o) if sel[o][5] is None else demote(q, o, sel[o][5])
            q, val = solver.solve(q, args.steps)
            if val < args.tol:
                r = q
                done = True
                log("%4d -> %4d nodes  surplus %4d  batch of %d  min w %.1e  (%.0f s)" % (
                    n0, r.points(), len(r.layout()) - solver.M, len(sel), r.w.min(), time.time() - t0))
                break
            size //= 2
        for tried, (score, cost, gain, lost, o, new, step, _) in enumerate([] if done else order[:args.tries]):
            if left() <= 0:
                break
            q, _ = solver.apply(r, orb, co, step * min(1.0, 3.0 / max(cost, 1e-300)), D)
            q = q.drop(o) if new is None else demote(q, o, new)
            q, val = solver.solve(q, args.steps)
            if val < args.tol:
                r = q
                done = True
                log("%4d -> %4d nodes  surplus %4d  try %2d  cost %.2f  %s%s  min w %.1e  (%.0f s)" % (
                    n0, r.points(), len(r.layout()) - solver.M, tried + 1, cost, "delete" if new is None else "to ",
                    new or "", r.w.min(), time.time() - t0))
                break
        if done:
            if r.points() < best.points():
                best = r
                save(best)
                kicks = 0
            continue
        if kicks >= args.kicks or left() <= 0:
            break
        # random null-space move of the best rule, then solve again
        kicks += 1
        r = best
        res, J, orb, co = solver.system(r)
        D = solver.scale(r, orb, co)
        A = J * D
        H = A @ A.T
        H[np.diag_indices_from(H)] += 1e-13 * np.mean(np.diag(H))
        y = rng.normal(size=len(orb))
        y -= A.T @ cho_solve(cho_factor(H, lower=True), A @ y)
        q, _ = solver.apply(r, orb, co, args.kick_size * y, D)
        q, val = solver.solve(q, args.steps)
        if val < args.tol:
            r = q
        log("kick %d: residual %.1e" % (kicks, val))
    return best


def make_rule(r, args, command, start):
    nodes = r.nodes()
    A = np.array(nodes)
    X, W = A[:, :3], A[:, 3]
    res = build_atlas.moment_residual("pyramid", args.degree, X, W)
    marg = float(build_atlas.margin("pyramid", X))
    gap = float(cKDTree(X).query(X, k=2)[0][:, 1].min()) if len(X) > 1 else 1.0
    if gap < 1e-5:
        print("warning: two nodes are only %.1e apart; continue with --moves axis" % gap, flush=True)
    if res > 1e-12 or marg <= 0 or W.min() <= 0:
        raise ValueError("not a PI rule: residual %.1e, margin %.1e, smallest weight %.1e" % (res, marg, W.min()))
    fam, tag = FAMILY[args.group]
    sym = rule_symmetry_key(dict(domain="pyramid", nodes=X, weights=W))
    return dict(id="CA-P3-%02d-%d-PI-%s" % (args.degree, len(W), tag), family=fam, domain="pyramid", dimension=3,
                degree=args.degree, points=len(W), quality="PI", symmetry=sym, origin="found",
                author="Claude (AI-assisted)", status="proposed",
                method="Orbit elimination with symmetry %s from %s (%d -> %d nodes): null-space ranking of orbit "
                       "deletions and demotions, damped minimum-norm Gauss-Newton with affine scaling." % (
                           args.group, start["id"], start["points"], len(W)),
                reproduce=dict(script="code/pyramid_elim.py", seed=args.seed, command=command),
                nodes=[row[:3] for row in nodes], weights=[row[3] for row in nodes], residual_reported=float(res))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("start")
    ap.add_argument("--degree", type=int)
    ap.add_argument("--group", choices=sorted(SIZE), default="C4v")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--moves", choices=("delete", "all", "axis"), default="all",
                    help="delete: whole orbits only; all: also onto a mirror plane; axis: also onto the axis (best)")
    ap.add_argument("--tries", type=int, default=12, help="candidates per step")
    ap.add_argument("--steps", type=int, default=80, help="iterations per solve")
    ap.add_argument("--kicks", type=int, default=3, help="random null-space restarts without progress")
    ap.add_argument("--kick-size", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=16, help="orbits removed at once while many unknowns are spare")
    ap.add_argument("--jitter", type=float, default=0.1)
    ap.add_argument("--yield-power", type=float, default=1.0)
    ap.add_argument("--price", type=float, default=5.0)
    ap.add_argument("--scarce", type=float, default=0.1)
    ap.add_argument("--min-surplus", type=int, default=0)
    ap.add_argument("--margin", type=float, default=1e-7, help="distance kept to the faces in (u, v, z)")
    ap.add_argument("--tol", type=float, default=2e-13)
    ap.add_argument("--time-limit", type=float, default=600)
    args = ap.parse_args(argv)
    start = load_rule(args.start)
    args.degree = args.degree or start["degree"]
    if start["domain"] != "pyramid" or start["degree"] < args.degree:
        ap.error("the start must be a pyramid rule of at least the target degree")
    command = "OPENBLAS_NUM_THREADS=1 python code/pyramid_elim.py " + " ".join(
        shlex.quote(a) for a in (argv if argv is not None else sys.argv[1:]))
    nodes = [list(x) + [w] for x, w in zip(start["nodes"], start["weights"])]
    rule = from_nodes(nodes, args.group)
    solver = Solver(args.degree, args.group, args.margin)
    print("degree %d %s: %d equations, start %d nodes, %d unknowns" % (
        args.degree, args.group, solver.M, rule.points(), len(rule.layout())), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    last = [None]

    def save(r):
        out = make_rule(r, args, command, start)
        path = args.out / (out["id"] + ".json")
        write_rule(str(path), out)
        if last[0] and last[0] != path:
            last[0].unlink()
        last[0] = path

    best = eliminate(rule, solver, args, np.random.default_rng(args.seed), lambda s: print(s, flush=True), save)
    print("best: %d nodes, %s" % (best.points(), last[0]), flush=True)


if __name__ == "__main__":
    main()
