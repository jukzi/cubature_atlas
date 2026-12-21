"""Fully symmetric moment continuation on staggered angular grids.

Run with OPENBLAS_NUM_THREADS=1 python code/moment_ladder.py triangle 2 --out /tmp/ladder
The row count n is independent of the total polynomial degree. Each start uses m = n or n+1
and one of two row parities. Simplex grids relax on the positive sphere before fitting. All grids use full symmetry without a preliminary rotation. Only moment equations change between
levels. Use the same orbit parameters, including square-root weights, throughout.
"""
import argparse
import json
import math
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from scipy.optimize import minimize
from scipy.spatial import cKDTree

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


def tetra_grid(n, m, phase):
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
    # Different angle triples can generate the same permutation orbit.
    _, ids = np.unique(np.round(pool, 12), axis=0, return_index=True)
    yield from pool[np.sort(ids), :3]


def cube_grid(n, m, parity):
    """Use every transverse row and every depth of the specified parity."""
    triples = {tuple(sorted((i, j, k)))
               for i in range(1, n + 1) for j in range(1, m + 1)
               for k in range((i + j + parity) % 2, m + 1, 2)}
    return np.sin(np.array(sorted(triples)) * (np.pi / (2 * m + 1)))


def z(domain, degree):
    kind, dim = DOMAINS[domain]
    return cg.counting_value("simplex" if kind == "T" else "cube", int(dim), degree)


def target_degree(domain, nodes):
    """Invert the Atlas counting value on the fully expanded node count."""
    degree = 1
    while z(domain, degree + 1) <= nodes:
        degree += 1
    return degree


def pack_simplex(points, orbits):
    """Relax full permutation orbits on the positive unit sphere in sqrt barycentrics."""
    v = np.sqrt(np.c_[points, 1 - points.sum(axis=1)])
    width = v.shape[1]
    # Tie coordinates fixed by the stabilizer, separately for each orbit.
    labels = np.round(v, 11) + 2 * np.arange(len(v))[:, None]
    ids = np.unique(labels.ravel(), return_inverse=True)[1]
    images = []
    for i, orbit in enumerate(orbits):
        seen = set()
        for perm in permutations(range(width)):
            key = tuple(labels[i, list(perm)])
            if key not in seen:
                seen.add(key)
                images.append([width*i + j for j in perm])
        if len(seen) != orbit.size:
            raise ValueError("Inconsistent simplex stabilizer")
    idx = np.array(images)
    count = len(idx)
    # The plotted packing uses inverse tenth powers of chord and wall distances.
    # A wall acts like the reflected point at twice the coordinate distance.

    def objective(t):
        q = t[ids].reshape(v.shape)
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        z = q / norm
        a = z.ravel()[idx]
        nb = cKDTree(a).query(a, min(count, 13))[1][:, 1:]
        diff = a[:, None, :] - a[nb]
        r2 = np.sum(diff**2, axis=-1)*count/2 + 1e-16
        weights = r2**-5
        forces = -5*count*diff*(weights/r2)[:, :, None]
        incoming = np.stack([
            np.bincount(nb.ravel(), weights=h.ravel(), minlength=count)
            for h in forces.transpose(2, 0, 1)
        ], axis=1)
        grad = forces.sum(1) - incoming
        wall = (a*np.sqrt(2*count))**-10
        grad -= 10*wall/a
        h = np.bincount(idx.ravel(), weights=grad.ravel()).reshape(v.shape)
        tangent = (h - z*(z*h).sum(1, keepdims=True))/norm
        energy = weights.sum() + wall.sum()
        return np.log(energy), np.bincount(ids, weights=tangent.ravel())/energy

    x = np.bincount(ids, weights=v.ravel())/np.bincount(ids)
    result = minimize(objective, x, jac=True, method='L-BFGS-B', bounds=[(1e-8, 2)]*len(x))
    if not result.success:
        raise RuntimeError(result.message)
    roots = result.x[ids].reshape(v.shape)
    roots /= np.linalg.norm(roots, axis=1, keepdims=True)
    for orbit, point in zip(orbits, roots[:, :-1]**2):
        orbit.subspace_coords = orbit.subspace_basis.T @ (point - orbit.subspace_origin)


def start(domain, n, m, parity):
    kind, dim = DOMAINS[domain]
    simplex = kind == "T"
    group = cg.build_symmetry_group("simplex" if simplex else "cube", int(dim), "full")
    grid = dict(triangle=triangle_grid, square=square_grid, cube=cube_grid, tetra=tetra_grid)
    points = grid[domain](n, m, parity)
    init = cg._initialize_simplex_orbits_from_points if simplex else cg._initialize_cube_orbits_from_points
    if simplex:
        points = np.array(list(points))
    orbits = init(points, group)
    if simplex:
        if domain == "tetra":
            points = np.array([o.representative_point() for o in orbits])
        pack_simplex(points, orbits)
    count = sum(o.size for o in orbits)
    for orbit in orbits:
        orbit.weight_sqrt = 1 / math.sqrt(count)
    return orbits, target_degree(domain, count)


@lru_cache(maxsize=12)
def basis(domain, d):
    kind, dim = DOMAINS[domain]
    cls = cg.SimplexBasis if kind == "T" else cg.CubeBasis
    return cg.prepare_symmetry(cls(int(dim), d), "full")[1]


def levels(target):
    yield from range(2, target, 2)
    yield target


def stage(sb, orbits, q, steps, buffer=0.):
    """Solve LM in moment space via Woodbury with block boundary Hessian."""
    lam = 0.25
    for it in range(steps):
        r, j, _ = cg.evaluate_residual_and_jacobian(sb, orbits, q)
        cost, grad, blocks = cg.evaluate_boundary_penalty(sb, orbits, q, buffer, 25.)
        cost += 0.5 * (r @ r)
        if cost < 2e-28:
            break
        diag = np.sum(j*j, axis=0)
        # A zero column contributes no moment derivative. Avoid division by zero.
        diag[diag == 0] = 1.0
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


def solve_target(domain, n, m, parity, out, orbits, target, direct):
    q = cg.pack_orbit_parameters(orbits)
    count = sum(o.size for o in orbits)
    record = dict(domain=domain, n=n, m=m, parity=parity, nodes=count, levels=[])
    for d in ([target] if direct else levels(target)):
        sb = basis(domain, d)
        budget = 60 if d < target else 250
        q, it = stage(sb, orbits, q, budget)
        err = np.linalg.norm(cg.evaluate_moment_residual(sb, orbits, q))
        margin = sb.base_basis.boundary_distance(cg.decode_orbit_representatives(orbits, q)[0])
        sol = None
        if d == target and it < 250 and err < 1e-7 and margin < 1e-9:
            q, extra = stage(sb, orbits, q, 250 - it, buffer=1e-7)
            it += extra
            err = np.linalg.norm(cg.evaluate_moment_residual(sb, orbits, q))
            margin = sb.base_basis.boundary_distance(cg.decode_orbit_representatives(orbits, q)[0])
        if err < 1e-10 and margin >= 0:
            err, q = cg.polish_minimum_norm_gauss_newton(sb, orbits, q, max_steps=budget - it, require_interior=True)
            margin = sb.base_basis.boundary_distance(cg.decode_orbit_representatives(orbits, q)[0])
            if err < 1e-12 and margin >= 0:
                sol = cg._build_solution_if_positive(sb, orbits, q, err, margin, 'PI')
        record['levels'].append([d, it, float(err), float(margin), sol is not None])
    # Intermediate degrees are warm starts only.
    if sol is not None:
        volume = dict(triangle=0.5, square=4., cube=8., tetra=1/6)[domain]
        weights = sol.weights*volume
        err = cg.compute_monomial_residual(sb.domain, sb.dimension, d, sol.nodes, weights)
        record['error'] = float(err)
        if err < 1e-11:
            record['degree'] = d
            rid = f"CA-{DOMAINS[domain]}-{d:02}-{count}-PI-SYM"
            script = 'code/moment_ladder.py'
            cmd = f'OPENBLAS_NUM_THREADS=1 python {script} {domain} {n} --m {m} --parity {parity} --degree {target} --out results'
            if domain in ('triangle', 'tetra'):
                method_start = 'spherical packing from angular lattice'
            else:
                method_start = 'angular lattice'
            method = 'direct geodesic LM' if direct else 'geodesic LM moment ladder'
            if direct:
                cmd += ' --direct'
            write_rule(out/(rid+'.json'), dict(id=rid, family='fully_symmetric', domain=domain,
                dimension=sb.dimension, degree=d, points=count, quality='PI', origin='found',
                author='OpenAI Codex (AI-assisted)', status='numerical',
                method=f'Full symmetry, {method_start} {n} x {m}, phase {parity}, {method} through degree {d}.',
                reproduce=dict(script=script, seed=None, command=cmd), residual_reported=float(err),
                nodes=sol.nodes.tolist(), weights=weights.tolist()))
    record['target'] = target
    print(json.dumps(record), flush=True)
    return record


def solve(domain, n, m, parity, out, target=None, direct=False):
    """Try increasing degrees from the same grid until the first missed target."""
    orbits, center = start(domain, n, m, parity)
    if target is not None:
        return solve_target(domain, n, m, parity, out, orbits, target, direct)
    results = []
    for degree in range(max(1, center - 3), center + 2):
        result = solve_target(domain, n, m, parity, out, orbits, degree, direct)
        results.append(result)
        if result.get("degree") != degree:
            break
    return results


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
