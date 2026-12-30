"""Theoretical-weight rules on the tesseract and the pentatope: Levenberg-Marquardt in angle coordinates.

Cube: x = cos(theta), rho = prod |sin(theta)|. Pentatope: lambda = u^2/|u|^2, rho = sqrt(prod lambda).
Equations are moments in a basis orthonormal on the domain. An optional finite group (sign changes and
permutations of the coordinates resp. permutations of the barycentric coordinates) reduces the system to
orbit representatives; an optional center node is added as a fixed node.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import itertools
import sys
import time
from math import factorial
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr, solve_triangular
from scipy.special import roots_jacobi

ATLAS = Path(__file__).resolve().parents[1]


def exponents(d):
    E = [e for e in itertools.product(range(d + 1), repeat=4) if sum(e) <= d]
    E.sort(key=lambda e: (sum(e), e))
    return np.array(E)


def legendre(t, d):
    """Values and derivatives of the orthonormal Legendre polynomials, shape (n, 4, d+1)."""
    P = np.zeros(t.shape + (d + 1,))
    D = np.zeros_like(P)
    P[..., 0] = 1
    if d:
        P[..., 1] = t
        D[..., 1] = 1
    for k in range(1, d):
        P[..., k + 1] = ((2 * k + 1) * t * P[..., k] - k * P[..., k - 1]) / (k + 1)
        D[..., k + 1] = D[..., k - 1] + (2 * k + 1) * P[..., k]
    s = np.sqrt(2 * np.arange(d + 1) + 1)
    return P * s, D * s


def jacobi_homogenized(u, v, du, dv, alpha, count):
    """v^n P_n^(alpha,0)(u/v) for n < count with gradients; u, v are linear in x."""
    P = [np.ones_like(u)]
    D = [np.zeros((len(u), 4))]
    if count > 1:
        P.append(((alpha + 2) * u + alpha * v) / 2)
        D.append(np.tile(((alpha + 2) * du + alpha * dv) / 2, (len(u), 1)))
    for n in range(1, count - 1):
        c = 2 * n + alpha
        a1 = 2 * (n + 1) * (n + alpha + 1) * c
        a2 = (c + 1) * alpha * alpha
        a3 = c * (c + 1) * (c + 2)
        a4 = 2 * (n + alpha) * n * (c + 2)
        lin = a3 * u + a2 * v
        P.append((lin * P[n] - a4 * v * v * P[n - 1]) / a1)
        D.append((lin[:, None] * D[n] + P[n][:, None] * (a3 * du + a2 * dv)
                  - a4 * (v * v)[:, None] * D[n - 1] - a4 * (2 * v * P[n - 1])[:, None] * dv) / a1)
    return P, D


def dubiner(x, E, d, grad):
    """Orthogonal polynomials on the 4-simplex; E[:, k] is the degree in collapsed direction k."""
    n = len(x)
    V = np.ones((n, len(E)))
    G = np.zeros((n, len(E), 4)) if grad else None
    s = np.ones(n)
    ds = np.zeros(4)
    for k in range(4):
        e = np.eye(4)[k]
        u = 2 * x[:, k] - s
        du = 2 * e - ds
        rest = E[:, k + 1:].sum(1)
        for tail in np.unique(rest):
            columns = np.where(rest == tail)[0]
            alpha = 2 * int(tail) + 3 - k
            P, D = jacobi_homogenized(u, s, du, ds, alpha, int(E[columns, k].max()) + 1)
            f = np.stack(P, axis=1)[:, E[columns, k]]
            if grad:
                df = np.stack(D, axis=1)[:, E[columns, k]]
                G[:, columns] = G[:, columns] * f[:, :, None] + df * V[:, columns, None]
            V[:, columns] = V[:, columns] * f
        s = s - x[:, k]
        ds = ds - e
    return V, G


def group_elements(simplex, generators):
    """Close the generators to a group of affine maps x -> A x + b."""
    elements = []
    if simplex:
        identity = (0, 1, 2, 3, 4)
        perms = {identity}
        frontier = [identity]
        while frontier:
            p = frontier.pop()
            for g in generators:
                q = tuple(p[i] for i in g)
                if q not in perms:
                    perms.add(q)
                    frontier.append(q)
        L = np.vstack((-np.ones(4), np.eye(4)))
        c = np.array([1.0, 0, 0, 0, 0])
        for p in sorted(perms, key=lambda p: (p != identity, p)):
            A = L[list(p)][1:]
            b = c[list(p)][1:]
            elements.append((A, b))
    else:
        identity = np.eye(4)
        found = [identity]
        frontier = [identity]
        while frontier:
            p = frontier.pop()
            for g in generators:
                q = g @ p
                if not any(np.array_equal(q, f) for f in found):
                    found.append(q)
                    frontier.append(q)
        elements = [(A, np.zeros(4)) for A in found]
    return elements


def signed(perm, signs):
    A = np.zeros((4, 4))
    for i in range(4):
        A[i, perm[i]] = signs[i]
    return A


CUBE_GROUPS = {
    "1": [],
    "c": [-np.eye(4)],
    "c4": [signed((1, 2, 3, 0), (1, 1, 1, 1))],
    "cz4": [signed((1, 2, 3, 0), (1, 1, 1, 1)), -np.eye(4)],
    "r4": [signed((1, 2, 3, 0), (1, 1, 1, -1))],
    "i4": [signed((1, 0, 3, 2), (-1, 1, -1, 1))],
    "s2": [signed((0, 1, 2, 3), (-1, -1, 1, 1)), signed((0, 1, 2, 3), (1, 1, -1, -1))],
    "s3": [signed((0, 1, 2, 3), (-1, -1, 1, 1)), signed((0, 1, 2, 3), (1, -1, -1, 1)), signed((0, 1, 2, 3), (1, 1, -1, -1))],
    "s4": [signed((0, 1, 2, 3), tuple(-1 if i == j else 1 for i in range(4))) for j in range(4)],
    "q8": [signed((1, 0, 3, 2), (-1, 1, -1, 1)), signed((2, 3, 0, 1), (-1, 1, 1, -1))],
    "q24": [signed((1, 0, 3, 2), (-1, 1, -1, 1)), signed((2, 3, 0, 1), (-1, 1, 1, -1)), signed((0, 2, 3, 1), (1, 1, 1, 1))],
    "c3": [signed((0, 2, 3, 1), (1, 1, 1, 1))],
    "cz3": [signed((0, 2, 3, 1), (1, 1, 1, 1)), -np.eye(4)],
}
SIMPLEX_GROUPS = {
    "1": [],
    "c2": [(1, 0, 2, 3, 4)],
    "v2": [(1, 0, 3, 2, 4)],
    "c3": [(1, 2, 0, 3, 4)],
    "c4": [(1, 2, 3, 0, 4)],
    "v4": [(1, 0, 3, 2, 4), (2, 3, 0, 1, 4)],
    "c5": [(1, 2, 3, 4, 0)],
    "c6": [(1, 2, 0, 4, 3)],
    "s3": [(1, 2, 0, 3, 4), (1, 0, 2, 3, 4)],
    "d5": [(1, 2, 3, 4, 0), (0, 4, 3, 2, 1)],
    "a4": [(1, 2, 0, 3, 4), (1, 0, 3, 2, 4)],
    "f20": [(1, 2, 3, 4, 0), (0, 2, 4, 1, 3)],
}


class Problem:
    def __init__(self, domain, degree, group="1", center=0):
        self.simplex = domain == "pentatope"
        self.d = degree
        self.E = exponents(degree)
        self.G = group_elements(self.simplex, (SIMPLEX_GROUPS if self.simplex else CUBE_GROUPS)[group])
        self.order = len(self.G)
        self.center = center
        M = len(self.E)
        if self.simplex:
            n = degree + 1
            axes = []
            for k in range(4):
                t, w = roots_jacobi(n, 3 - k, 0)
                axes.append(((t + 1) / 2, w / w.sum()))
            grid = np.array(list(itertools.product(*[v[0] for v in axes])))
            qw = np.prod(np.array(list(itertools.product(*[v[1] for v in axes]))), axis=1)
            x = np.zeros_like(grid)
            left = np.ones(len(grid))
            for k in range(4):
                x[:, k] = left * grid[:, k]
                left = left * (1 - grid[:, k])
            V = dubiner(x, self.E, degree, False)[0]
            self.scale = 1 / np.sqrt(qw @ (V * V))
        # Orthonormal basis of the invariant moment space.
        rng = np.random.default_rng(12345)
        if self.order > 1:
            S = np.zeros((2 * M, M))
            y = rng.dirichlet(np.ones(5), 2 * M)[:, 1:] if self.simplex else rng.uniform(-1, 1, (2 * M, 4))
            for A, b in self.G:
                S += self.basis_values(y @ A.T + b)
            S /= self.order
            _, sv, vt = np.linalg.svd(S, full_matrices=False)
            keep = vt[sv > sv[0] * 1e-9].T
            # Remove the constant function (first basis function).
            keep = keep[1:]
            u, sv, _ = np.linalg.svd(keep, full_matrices=False)
            self.U = u[:, sv > 1e-8]
        else:
            self.U = None
        self.m = M - 1 if self.U is None else self.U.shape[1]
        self.center_values = None
        if center:
            c = np.full((1, 4), 0.2 if self.simplex else 0.0)
            self.center_values = self.project(self.basis_values(c))[0]
            self.center_rho = 5 ** -2.5 if self.simplex else 1.0

    def values(self, x, grad=False):
        if self.simplex:
            V, G = dubiner(x, self.E, self.d, grad)
            return V * self.scale, None if G is None else G * self.scale[None, :, None]
        P, D = legendre(x, self.d)
        f = [P[:, k, self.E[:, k]] for k in range(4)]
        V = f[0] * f[1] * f[2] * f[3]
        if not grad:
            return V, None
        g = []
        for k in range(4):
            h = D[:, k, self.E[:, k]].copy()
            for j in range(4):
                if j != k:
                    h *= f[j]
            g.append(h)
        return V, np.stack(g, axis=2)

    def basis_values(self, x):
        return self.values(x)[0]

    def project(self, V):
        return V[:, 1:] if self.U is None else V[:, 1:] @ self.U

    def geometry(self, z):
        """Nodes, rho, dx/dz and drho/dz of the representatives."""
        if self.simplex:
            n = len(z)
            s = (z * z).sum(1)
            lam = z * z / s[:, None]
            x = lam[:, 1:]
            a = np.abs(z)
            sg = np.where(z >= 0, 1.0, -1.0)
            pr = a.prod(1)
            rho = pr / s ** 2.5
            others = np.empty_like(z)
            for k in range(5):
                others[:, k] = np.delete(a, k, axis=1).prod(1)
            drho = sg * others / s[:, None] ** 2.5 - 5 * z * (pr / s ** 3.5)[:, None]
            dx = -2 * lam[:, 1:, None] * z[:, None, :] / s[:, None, None]
            for k in range(4):
                dx[:, k, k + 1] += 2 * z[:, k + 1] / s
            return x, rho, dx, drho
        x = np.cos(z)
        si = np.sin(z)
        a = np.abs(si)
        sg = np.where(si >= 0, 1.0, -1.0)
        rho = a.prod(1)
        drho = np.empty_like(z)
        for k in range(4):
            drho[:, k] = sg[:, k] * np.cos(z[:, k]) * np.delete(a, k, axis=1).prod(1)
        dx = np.zeros((len(z), 4, 4))
        for k in range(4):
            dx[:, k, k] = -si[:, k]
        return x, rho, dx, drho

    def system(self, z, jac=True):
        x, rho, dx, drho = self.geometry(z)
        V, dV = self.values(x, jac)
        V = self.project(V)
        total = self.order * rho.sum()
        num = self.order * (rho @ V)
        if self.center:
            total += self.center_rho
            num = num + self.center_rho * self.center_values
        r = num / total
        if not jac:
            return r
        n, nz = z.shape
        G = np.einsum("imk,ikl->lim", dV, dx)
        out = np.empty((nz, n, V.shape[1]))
        for l in range(nz):
            H = self.project(G[l])
            out[l] = self.order / total * (rho[:, None] * H + drho[:, l, None] * (V - r))
        return r, out.transpose(2, 1, 0).reshape(V.shape[1], n * nz)

    def random_start(self, n, rng):
        if self.simplex:
            return rng.normal(size=(n, 5))
        return rng.uniform(0, np.pi, size=(n, 4))

    def normalize(self, z):
        if self.simplex:
            return z / np.linalg.norm(z, axis=1)[:, None]
        return z

    radius = 0.3

    def solve(self, z, maxit=1500, verbose=False, deadline=1e18):
        r, J = self.system(z)
        cost = r @ r
        mu = 1e-3 * np.max(np.einsum("ij,ij->i", J, J))
        history = []
        for it in range(maxit):
            A = J @ J.T
            while True:
                ct = np.inf
                try:
                    c = cho_factor(A + mu * np.eye(len(r)), check_finite=False)
                    y = cho_solve(c, r, check_finite=False)
                    step = -(J.T @ y).reshape(z.shape)
                    size = np.abs(step).max()
                    if size < self.radius * 1.5:
                        trial = self.normalize(z + step)
                        rt = self.system(trial, False)
                        ct = rt @ rt
                        lin = r + J @ step.ravel()
                        gain = (cost - ct) / max(cost - lin @ lin, 1e-300)
                except np.linalg.LinAlgError:
                    pass
                if ct < cost:
                    z = trial
                    if gain > 0.6:
                        mu /= 4
                    elif gain < 0.2:
                        mu *= 2
                    mu = max(mu, 1e-13)
                    break
                mu = mu * 4
                if mu > 1e9:
                    return z, np.sqrt(cost)
            r, J = self.system(z)
            cost = r @ r
            history.append(cost)
            if verbose and it % 20 == 0:
                print("  it", it, "res", np.sqrt(cost), "mu", mu, "minrho", self.geometry(z)[1].min(), flush=True)
            if cost < 1e-22:
                break
            if it > 150 and cost > 0.7 * history[-100]:
                break
            if it > 300 and cost > 1e-8 and cost > 0.3 * history[-200]:
                break
            if time.time() > deadline:
                break
        if cost < 1e-14:
            for _ in range(5):
                r, J = self.system(z)
                step = -np.linalg.lstsq(J, r, rcond=1e-12)[0].reshape(z.shape)
                trial = self.normalize(z + step)
                rt = self.system(trial, False)
                if rt @ rt >= r @ r:
                    break
                z = trial
        r = self.system(z, False)
        return z, np.linalg.norm(r)

    def rule(self, z):
        x, rho, _, _ = self.geometry(z)
        nodes = np.vstack([x @ A.T + b for A, b in self.G])
        dens = np.tile(rho, self.order)
        if self.center:
            nodes = np.vstack((nodes, np.full((1, 4), 0.2 if self.simplex else 0.0)))
            dens = np.append(dens, self.center_rho)
        # Recompute the density from the stored coordinates, exactly as the atlas check does.
        if self.simplex:
            lam = np.c_[1 - nodes.sum(1), nodes]
            dens = np.sqrt(np.prod(np.maximum(lam, 0), axis=1))
        else:
            dens = np.prod(np.sqrt(np.maximum(1 - nodes * nodes, 0)), axis=1)
        volume = 1 / 24 if self.simplex else 16.0
        return nodes, volume * dens / dens.sum()


def check(domain, degree, x, w):
    """Largest relative monomial residual and the smallest weight and margin."""
    res = 0.0
    for e in exponents(degree):
        if domain == "pentatope":
            exact = np.prod([factorial(int(i)) for i in e]) / factorial(4 + int(e.sum()))
        else:
            exact = np.prod([2 / (i + 1) if i % 2 == 0 else 0.0 for i in e])
        value = w @ np.prod(x ** e, axis=1)
        res = max(res, abs(value - exact) / max(abs(exact), 1e-3 if domain == "tesseract" else 1e-30))
    if domain == "pentatope":
        margin = min(x.min(), (1 - x.sum(1)).min())
    else:
        margin = (1 - np.abs(x)).min()
    return res, w.min(), margin


def write(out, domain, degree, x, w, seed, command, method):
    sys.path.insert(0, str(ATLAS / "tools"))
    from rule_io import dumps_rule, with_symmetry
    symbol = "T4" if domain == "pentatope" else "C4"
    name = f"CA-{symbol}-{degree:02d}-{len(w)}-PI-TW"
    rule = dict(id=name, domain=domain, family="theoretical_weights", dimension=4, degree=degree, points=len(w),
                quality="PI", origin="found", status="proposed", method=method,
                reproduce=dict(script="code/tw4d_lm.py", seed=seed, command=command),
                nodes=x.tolist(), weights=w.tolist())
    try:
        rule = with_symmetry(rule)
    except Exception as exc:
        print("symmetry key failed", exc)
    folder = Path(out) / "atlas/asym/theoretical_weights" / domain
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (name + ".json")).write_text(dumps_rule(rule), encoding="utf8")
    return folder / (name + ".json")


def search(a):
    start = time.time()
    P = Problem(a.domain, a.degree, a.group, a.center)
    nz = 5 if a.domain == "pentatope" else 4
    bound = int(np.ceil(P.m / 4))
    orbits = a.orbits or bound + a.extra
    total = orbits * P.order + a.center
    print(f"{a.domain} d={a.degree} group={a.group} order={P.order} equations={P.m} orbits={orbits} (bound {bound}) nodes={total}", flush=True)
    for seed in range(a.seed, a.seed + a.seeds):
        if time.time() - start > a.budget:
            break
        rng = np.random.default_rng(seed)
        z = P.normalize(P.random_start(orbits, rng))
        t = time.time()
        z, res = P.solve(z, maxit=a.maxit, verbose=a.verbose, deadline=start + a.budget)
        ok = False
        if res < 1e-10:
            x, w = P.rule(z)
            err, wmin, margin = check(a.domain, a.degree, x, w)
            dist = np.linalg.norm(x[:, None] - x[None], axis=2)[np.triu_indices(len(x), 1)].min()
            ok = err < 1e-12 and wmin > 1e-9 and margin > 1e-9 and dist > 1e-6
            print(f" seed {seed} res {res:.1e} mono {err:.1e} wmin {wmin:.1e} margin {margin:.1e} dist {dist:.1e} {time.time()-t:.1f}s", flush=True)
        else:
            print(f" seed {seed} res {res:.1e} {time.time()-t:.1f}s", flush=True)
        if ok:
            command = f"python code/tw4d_lm.py {a.domain} {a.degree} --group {a.group} --center {a.center} --orbits {orbits} --seed {seed} --seeds 1 --out results"
            method = ("Levenberg-Marquardt on moments in an orthonormal basis, weights fixed to the theoretical weights, "
                      "angle coordinates, random start" + ("" if P.order == 1 else f", invariant under a group of order {P.order}") + ".")
            print("WROTE", write(a.out, a.domain, a.degree, x, w, seed, command, method), flush=True)
            return True
    return False


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=("tesseract", "pentatope"))
    p.add_argument("degree", type=int)
    p.add_argument("--group", default="1")
    p.add_argument("--center", type=int, default=0)
    p.add_argument("--orbits", type=int, default=0)
    p.add_argument("--extra", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--maxit", type=int, default=1500)
    p.add_argument("--budget", type=float, default=300)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", default="results")
    search(p.parse_args())
