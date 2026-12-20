"""Fully symmetric moment continuation on staggered angular grids.

Run with OPENBLAS_NUM_THREADS=1 python code/moment_ladder.py triangle 2 --out /tmp/ladder
The row count n is independent of the total polynomial degree. Each start uses m = n or n+1
and one of two row parities. The 3D grids are subsampled before fitting. Only moment equations change between
levels. Use the same orbit parameters, including square-root weights, throughout.
"""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

import cubature_generic as cg
from rule_io import write_rule

DOMAINS = {"triangle": "T2", "square": "C2", "tetra": "T3", "cube": "C3"}


def triangle_grid(n, m, parity):
    for i in range(n):
        for j in range(m):
            phi = (j + 1 - ((i + parity) % 2) / 2) * math.pi / (4 * m)
            theta = (i + 0.65) / n * math.atan(1 / math.cos(phi))
            yield np.array([(math.sin(theta) * f(phi)) ** 2 for f in (math.cos, math.sin)])


def square_grid(n, m, parity):
    def coordinate(i, rows):
        # Edge distance of 0.77 spacings as in square_lattice_start.
        return math.sin(math.pi * (i - (rows - 1) / 2) / (rows + 0.54))

    return [np.array(pair) for pair in sorted({
        tuple(sorted((abs(coordinate(i, n)), abs(coordinate(j, m)))))
        for i in range(n) for j in range(m) if (i + j) % 2 == parity
    })]


def tetra_grid(n, m, phase, degree):
    # Hopf angles on the sphere of square-root barycentric coordinates.
    def fractions(size):
        return np.sin((np.arange(size) + 0.5) * np.pi / (2 * size)) ** 2

    arrays = []
    for size in (n, n+1):
        i, j = np.nonzero((np.indices((n, m)).sum(axis=0) + phase) % 2 == size % 2)
        b, c = fractions(n)[i, None], fractions(m)[j, None]
        a = fractions(size)[None, :]
        rows = np.stack((a*b, a*(1-b), (1-a)*c, (1-a)*(1-c)), axis=-1)
        arrays.append(rows.reshape(-1, 4))
    pool = np.sort(np.concatenate(arrays), axis=1)
    if n <= 4:
        _, ids = np.unique(np.round(pool, 12), axis=0, return_index=True)
        yield from pool[np.sort(ids), :3]
        return
    # Sorted sqrt coordinates give the smallest spherical distance over S4.
    # Discard seeds too close to a face before farthest-point sampling.
    pool = pool[pool[:, 0] > 0.15 / degree**2]
    sphere = np.sqrt(pool)
    dist = np.full(len(pool), np.inf)
    idx = np.argmax(pool[:, 0])
    budget = invariant_count(degree) + max(2, invariant_count(degree) // 6)
    while budget > 0:
        point = pool[idx]
        yield point[:3]
        budget -= 1 + np.count_nonzero(np.diff(point) > 1e-6)
        dist = np.minimum(dist, 1 - sphere @ sphere[idx])
        idx = np.argmax(dist)
        if dist[idx] < 1e-12:
            break


def invariant_count(d):
    return sum((d - 4*k - 3*j) // 2 + 1 for k in range(d//4+1)
               for j in range((d-4*k)//3+1))


def cube_grid(n, m, parity, size):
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


def start(domain, n, m, parity):
    dim = int(DOMAINS[domain][1])
    simplex = DOMAINS[domain][0] == "T"
    group = cg.build_symmetry_group("simplex" if simplex else "cube", dim, "full")
    if domain == "triangle":
        points = triangle_grid(n, m, parity)
        degree = min(3*n + 1, 42)
    elif domain == "square":
        points = square_grid(n, m, parity)
        degree = 2*n + 1 if n != m else 2*((n+1)//2) + 1
        if n == 2 and n == m:
            degree = 3
    elif domain == "cube":
        size = min(m, 6 + max(0, n-5)//12)
        points = np.sin(cube_grid(n, m, parity, size))
        degree = 4*size - 1 + 2 * (n>=5)
    else:
        degree = min(16, 7 + max(0,n-5)//5)
        points = tetra_grid(n, m, parity, degree)
    init = cg._initialize_simplex_orbits_from_points if simplex else cg._initialize_cube_orbits_from_points
    orbits = init(points, group)
    if domain == "triangle" and n <= 4:
        params = sum(o.num_unknowns for o in orbits)
        degree = 1
        while sum((degree+1-3*j)//2+1 for j in range((degree+1)//3+1)) <= params:
            degree += 1
    if domain == "tetra" and n <= 4:
        params = sum(o.num_unknowns for o in orbits)
        while invariant_count(degree+1) <= params:
            degree += 1
    count = sum(o.size for o in orbits)
    for o in orbits:
        o.weight_sqrt = 1 / math.sqrt(count)
    return orbits, degree


@lru_cache(maxsize=12)
def basis(domain, d):
    kind, dim = DOMAINS[domain]
    cls = cg.SimplexBasis if kind == "T" else cg.CubeBasis
    return cg.prepare_symmetry(cls(int(dim), d), "full")[1]


def levels(target):
    k = 5 if target <= 17 else 9
    while k < target:
        yield k
        k = 2*k - 1
    yield target


def stage(sb, orbits, q, steps, buffer=0.):
    """Solve LM in moment space via Woodbury with block boundary Hessian."""
    lam = 0.25
    history = []
    for it in range(steps):
        r, j, _ = cg.evaluate_residual_and_jacobian(sb, orbits, q)
        cost, grad, blocks = cg.evaluate_boundary_penalty(sb, orbits, q, buffer, 25.)
        cost += 0.5 * (r @ r)
        history.append(cost)
        if len(history) > 10 and cost > 0.995*history[-11]:
            break
        if cost < 2e-28:
            break
        diag = np.sum(j*j, axis=0)
        # Limit the movement of weakly constrained coordinates near a face.
        diag = np.maximum(diag, diag.max()*0.02)
        for retry in range(12):
            # Apply (diag(J'J) + H_penalty / lambda)^-1 to J' and the gradient.
            jt = j.T / diag[:, None]
            g = grad / diag
            for i, size, h in blocks:
                ix = slice(i, i+size)
                mat = np.diag(diag[ix]) + h / lam
                jt[ix] = np.linalg.solve(mat, j.T[ix])
                g[ix] = np.linalg.solve(mat, grad[ix])
            gram = j @ jt
            gram.flat[::len(r)+1] += lam
            factor = cho_factor(gram)
            v = -jt @ cho_solve(factor, r - j @ g / lam) - g / lam
            if retry == 0:
                curvature = cg.evaluate_directional_second_derivative(sb, orbits, q, v)
                acc = -jt @ cho_solve(factor, curvature)
                if np.linalg.norm(acc) <= .8*np.linalg.norm(v):
                    v += 0.5*acc
            trial = q + v
            penalty = cg.evaluate_boundary_penalty(sb, orbits, trial, buffer, 25.)[0]
            if penalty < cost:
                rt = cg.evaluate_moment_residual(sb, orbits, trial)
                if penalty + 0.5*(rt @ rt) < cost:
                    q = trial
                    lam = max(lam/3, 1e-13)
                    break
            lam *= 5
        else:
            break
    return q, it + 1


def solve(domain, n, m, parity, out, target=None, direct=False):
    orbits, default = start(domain, n, m, parity)
    target = target or default
    q = cg.pack_orbit_parameters(orbits)
    count = sum(o.size for o in orbits)
    record = dict(domain=domain, n=n, m=m, parity=parity, nodes=count, levels=[])
    best = None
    for d in ([target] if direct else levels(target)):
        sb = basis(domain, d)
        q, it = stage(sb, orbits, q, 60 if d < target else 80)
        err = np.linalg.norm(cg.evaluate_moment_residual(sb, orbits, q))
        margin = sb.base_basis.boundary_distance(cg.decode_orbit_representatives(orbits, q)[0])
        sol = None
        if d == target and err < 1e-7 and margin < 1e-9:
            q, extra = stage(sb, orbits, q, 15, buffer=1e-7)
            it += extra
            err = np.linalg.norm(cg.evaluate_moment_residual(sb, orbits, q))
            margin = sb.base_basis.boundary_distance(cg.decode_orbit_representatives(orbits, q)[0])
        if err < 1e-10 and margin >= 0:
            err, q = cg.polish_minimum_norm_gauss_newton(sb, orbits, q, max_steps=4, require_interior=True)
            margin = sb.base_basis.boundary_distance(cg.decode_orbit_representatives(orbits, q)[0])
            if err < 1e-12 and margin >= 0:
                sol = cg._build_solution_if_positive(sb, orbits, q, err, margin, 'PI')
        record['levels'].append([d, it, float(err), float(margin), sol is not None])
        if sol is not None:
            best = d, sol
    if best:
        d, sol = best
        volume = dict(triangle=0.5, square=4., cube=8., tetra=1/6)[domain]
        weights = sol.weights*volume
        err = cg.compute_monomial_residual(sb.domain, sb.dimension, d, sol.nodes, weights)
        record['error'] = float(err)
        if err < 1e-11:
            record['degree'] = d
            rid = f"CA-{DOMAINS[domain]}-{d:02}-{count}-PI-SYM"
            script = 'code/moment_ladder.py'
            cmd = f'OPENBLAS_NUM_THREADS=1 python {script} {domain} {n} --m {m} --parity {parity} --degree {target} --out results'
            method = 'direct geodesic LM' if direct else 'geodesic LM moment ladder'
            if direct:
                cmd += ' --direct'
            write_rule(out/(rid+'.json'), dict(id=rid, family='fully_symmetric', domain=domain,
                dimension=sb.dimension, degree=d, points=count, quality='PI', origin='found',
                author='OpenAI Codex (AI-assisted)', status='numerical',
                method=f'Full symmetry, angular lattice {n} x {m}, phase {parity}, {method} through degree {d}.',
                reproduce=dict(script=script, seed=None, command=cmd), residual_reported=float(err),
                nodes=sol.nodes.tolist(), weights=weights.tolist()))
    print(json.dumps(record), flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', choices=DOMAINS)
    parser.add_argument('n', type=int)
    parser.add_argument('--m', type=int)
    parser.add_argument('--parity', type=int, choices=[0,1])
    parser.add_argument('--degree', type=int)
    parser.add_argument('--direct', action='store_true', help='skip intermediate degrees for comparison')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.n < 2 or (args.m is not None and args.m not in (args.n, args.n+1)):
        parser.error('use n >= 2 and m = n or n+1')
    if args.degree is not None and args.degree < 1:
        parser.error('degree must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    for m in [args.m] if args.m else [args.n, args.n+1]:
        for phase in [args.parity] if args.parity is not None else [0,1]:
            dest = args.out / f"{args.domain}-{args.n}-{m}-{phase}"
            dest.mkdir(exist_ok=True)
            solve(args.domain, args.n, m, phase, dest, args.degree, args.direct)
