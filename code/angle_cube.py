"""Fully symmetric cube search on staggered rows in arcsine coordinates.

Run OPENBLAS_NUM_THREADS=1 python code/angle_cube.py 2. In the nonnegative
octant, row indices run from 1 to n and 1 to m. Successive depths in a
row differ by two, starting at zero or one in a checkerboard pattern.
Signed permutation closure gives all 48 symmetries; ties remain tied
within their orbit during the solve.

Rounds 1 to 4 start at the largest odd degree allowed by counting
independent even moments, then try lower odd degrees. Rounds 5 to 50
use a bounded dual solve. Every twelve rounds, increase the angular
level budget by one (six to nine). Start at degree 4 * levels - 1
and increase by two halfway through that block. The orbit subsets
keep the original angles and parity, so each n has distinct starts.

The output directory /tmp/roundN/cube contains numerical candidates.
Run tools/verify_rigorous.py --strict --save on them before inclusion.
The bounded solver logs n, m, parity, degree, orbit count, node count
(or failed), and the norm of the reduced Legendre residual.
"""
import argparse
from itertools import permutations, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cho_factor, cho_solve

import cubature_generic as cg
from cube_cheb_s6 import legendre_eval2
from rule_io import write_rule


def lattice(n, m, parity):
    rows = product(range(1, n + 1), range(1, m + 1))
    triples = {tuple(sorted((i, j, k))) for i, j in rows
               for k in range((i + j + parity) % 2, m + 1, 2)}
    return np.sin(np.array(sorted(triples)) * (np.pi / (2 * m + 1)))


def moments(degree):
    h = degree // 2
    return sum(1 for i in range(h + 1) for j in range(i + 1)
               for k in range(j + 1) if i + j + k <= h)


def search(n):
    group = cg.build_symmetry_group("cube", 3, "full")
    best = {}
    for m, parity in product([n, n + 1], range(2)):
        orbits = cg._initialize_cube_orbits_from_points(lattice(n, m, parity), group)
        dof = len(cg.pack_orbit_parameters(orbits))
        degree = 1
        while moments(degree + 2) <= dof:
            degree += 2
        for d in range(degree, max(1, degree - 8), -2):
            _, basis = cg.prepare_symmetry(cg.CubeBasis(3, d), "full")
            sol = cg.solve_from_single_start(basis, orbits)
            print(n, m, parity, d, sum(o.size for o in orbits),
                  sol.quality if sol else "failed", flush=True)
            if sol is None or sol.quality != "PI":
                continue
            res = cg.compute_monomial_residual("cube", 3, d, sol.nodes, 8 * sol.weights)
            if res <= 1e-11:
                if d not in best or len(sol.nodes) < len(best[d][0].nodes):
                    best[d] = sol, m, parity, res
                break
    return best


def orbit(x):
    return sorted({tuple(v * sign for v, sign in zip(row, signs))
                   for row in permutations(x) for signs in product([-1, 1], repeat=3)})


def sparse_start(n, m, parity, size):
    """Select parity-preserving row/depth subsets on a near-uniform angular grid."""
    # Odd indices go to odd indices and even to even. This keeps both
    # staggerings as true subsets of the requested higher resolution lattice.
    def select(limit, count):
        result = [0]
        for j in range(1, count + 1):
            t = j * (limit + 0.5) / (count + 0.5)
            v = min(limit - (limit - j) % 2, j + 2 * round((t - j) / 2))
            result.append(max(result[-1] + 1, v))
        return result

    b = select(m, size)
    a = b[:size - (m - n) + 1]
    triples = {tuple(sorted((i, j, k))) for i in a[1:] for j in b[1:]
               for k in b if (i + j + k) % 2 == parity}
    return np.array(sorted(triples)) * (np.pi / (2 * m + 1))


def dual_fit(angles, d, steps=22):
    """Minimum-norm updates via the moment Gram matrix, with geodesic acceleration.

    Use the sine of each free angle and squared orbit masses to maintain PI.
    Tied coordinates share one angle, zero coordinates stay fixed.
    """
    size = np.array([len(orbit(v)) for v in angles])
    mass = size * np.prod(np.cos(angles), axis=1)
    w = np.sqrt(mass / mass.sum())
    h = d // 2
    exps = [(i, j, k) for i in range(h+1) for j in range(i+1)
            for k in range(j+1) if i+j+k <= h]
    powers = [sorted(set(permutations(row))) for row in exps]
    idx = np.cumsum([0] + [len(p) for p in powers])
    I, J, K = (2 * np.array([v for group in powers for v in group])).T
    scale = np.sqrt(np.diff(idx))[:, None]
    count = len(w)
    links = []
    for i, row in enumerate(angles):
        for v in sorted(set(row) - {0.0}):
            links.append((i, np.nonzero(row == v)[0]))
    proj = np.zeros((3 * count, len(links)))
    for col, (i, axes) in enumerate(links):
        proj[axes * count + i, col] = 1.0

    def reduce_perms(t):
        return np.add.reduceat(t, idx[:-1], axis=0) / scale

    def split(step):
        return (proj @ step[count:]).reshape(3, count).T, step[:count]

    damping = 0.05
    # For F = sum w² P(x), J includes the orbit weight factor.
    # The second derivative along (u, dw) has three contributions:
    # w² D²P[u,u] + 4 w dw DP[u] + 2 dw² P. Both solves reuse J Jᵀ.
    for _ in range(steps):
        x = np.sin(angles)
        c = np.cos(angles)
        p, dp, ddp = legendre_eval2(d, x.T.ravel())

        def take(tab):
            return tab[I, :count], tab[J, count:2*count], tab[K, 2*count:]

        a, b, e = take(p)
        basis = reduce_perms(a*b*e)
        r = basis @ (w*w)
        r[0] -= 8**-0.5
        err = np.linalg.norm(r)
        if err < 5e-14:
            nodes, weights = [], []
            for xi, wi, length in zip(x, w, size):
                imgs = orbit(xi)
                if len(imgs) != length or wi*wi < 1e-15:
                    return None, err
                nodes.extend(imgs)
                weights.extend([wi*wi/length] * length)
            return SimpleNamespace(nodes=np.array(nodes), weights=np.array(weights)), err
        da, db, de = take(dp*c.T.ravel())
        grad = [reduce_perms(da*b*e), reduce_perms(a*db*e), reduce_perms(a*b*de)]
        jac = np.hstack([basis*(2*w), np.hstack([g*(w*w) for g in grad]) @ proj])
        gram = jac @ jac.T
        gram.flat[::len(r)+1] += damping
        factor = cho_factor(gram)
        v = -jac.T @ cho_solve(factor, r)
        u, dw = split(v)
        ua, ub, ue = u.T
        dda, ddb, dde = take(ddp*c.T.ravel()**2 - dp*x.T.ravel())
        second = reduce_perms(
            dda*b*e*ua**2 + a*ddb*e*ub**2 + a*b*dde*ue**2
            + 2*(da*db*e*ua*ub + da*b*de*ua*ue + a*db*de*ub*ue))
        first = sum(g*du for g, du in zip(grad, u.T))
        curvature = second @ (w*w) + first @ (4*w*dw) + basis @ (2*dw*dw)
        acc = -jac.T @ cho_solve(factor, curvature)
        if np.linalg.norm(acc) < 0.8 * np.linalg.norm(v):
            u, dw = split(v + acc/2)
        trust = min(1.0, 0.08 / max(1e-16, np.abs(u).max()))
        angles = angles + u * trust
        w = w + dw * trust
        damping *= 0.25
    return None, err


def bounded_search(n):
    best = {}
    for m, parity in product([n, n+1], range(2)):
        size = min(m, 6 + (n - 5)//12)
        start = sparse_start(n, m, parity, size)
        d = 4 * size - 1 + 2 * (((n - 5) % 12) >= 6)
        sol, err = dual_fit(start, d)
        print(n, m, parity, d, len(start), len(sol.nodes) if sol else "failed",
              err, flush=True)
        if sol and (d not in best or len(best[d][0].nodes) > len(sol.nodes)):
            best[d] = sol, m, parity, float(err)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, choices=range(1, 51))
    n = parser.parse_args().n
    folder = Path(f"/tmp/round{n}/cube")
    folder.mkdir(parents=True, exist_ok=True)
    for d, (sol, m, parity, res) in (search(n) if n <= 4 else bounded_search(n)).items():
        count = len(sol.nodes)
        rid = f"CA-C3-{d:02d}-{count}-PI-SYM"
        write_rule(folder / (rid + ".json"), dict(
            id=rid, family="fully_symmetric", domain="cube", dimension=3,
            degree=d, points=count, quality="PI", origin="found",
            method=f"Arcsine lattice, {n} x {m} rows, parity {parity}, signed permutation closure. " +
                   ("Geodesic Levenberg-Marquardt with analytic Legendre derivatives."
                    if n <= 4 else "Parity-preserving thinning and dual geodesic Gauss-Newton with analytic Legendre derivatives."),
            author="OpenAI Codex (AI-assisted)",
            reproduce=dict(script="code/angle_cube.py", seed=None,
                           command=f"OPENBLAS_NUM_THREADS=1 python code/angle_cube.py {n}"),
            status="numerical", residual_reported=float(res),
            nodes=sol.nodes.tolist(), weights=(8 * sol.weights).tolist()))


if __name__ == "__main__":
    main()
