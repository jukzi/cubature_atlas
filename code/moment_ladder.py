"""Fully symmetric moment continuation on staggered angular grids.

Run with OPENBLAS_NUM_THREADS=1 python code/moment_ladder.py triangle 2 --out /tmp/ladder
The row count n is independent of the total polynomial degree. Cube starts use odd n
and all nonempty phases by default. All grids use full symmetry without a preliminary rotation. The default ladder uses reciprocal degree weights.
Use --direct or --frequency to compare alternative solvers.
"""
import argparse
from angular_barrier import AngularBarrier
from weight_teleport import StageBudget, WeightBarrier, WeightTeleport
import copy
import json
import math
import tempfile
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
from atlas_kernels import compiled
from scipy.linalg import cho_factor, cho_solve

import cubature_generic as cg
from rule_io import write_rule

DOMAINS = {"triangle": "T2", "square": "C2", "tetra": "T3", "cube": "C3"}


def simplex_grid(n, dim):
    """One representative per permutation of the half-step angular lattice."""
    def partitions(total, length, lower=0):
        if length == 1:
            yield (total,)
            return
        for first in range(lower, total // length + 1):
            for rest in partitions(total - first, length - 1, first):
                yield (first,) + rest

    step = (math.pi / 2) / (n - 1 + (dim + 1) / 2)
    for indices in partitions(n - 1, dim + 1):
        angles = (np.array(indices) + 0.5) * step
        values = np.sin(angles)**2
        yield values[:-1] / values.sum()


def _triangle_grid_rows(n, m, parity):
    result = np.empty((n*m, 2))
    for i in range(n):
        for j in range(m):
            phi = (j + 1 - ((i + parity) % 2) / 2) * math.pi / (4 * m)
            theta = (i + 0.65) / n * math.atan(1 / math.cos(phi))
            result[i*m+j, 0] = (math.sin(theta) * math.cos(phi)) ** 2
            result[i*m+j, 1] = (math.sin(theta) * math.sin(phi)) ** 2
    return result


_triangle_grid_fast = compiled(_triangle_grid_rows)


def triangle_grid(n, m, parity):
    if _triangle_grid_fast is not None and n*m >= 16:
        yield from _triangle_grid_fast(n, m, parity)
        return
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


def odd_cube_grid(n, parity):
    """Signed permutations close phase one onto all mixed-parity triples."""
    from itertools import combinations_with_replacement
    if n < 1 or n % 2 == 0 or parity not in (0, 1) or (n == 1 and parity == 1):
        raise ValueError("Expected odd n and a nonempty cube phase")
    triples = [t for t in combinations_with_replacement(range(n//2 + 1), 3)
               if len({i % 2 for i in t}) == parity + 1]
    return np.sin(np.array(triples) * (np.pi / n))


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


def start(domain, n, m=None, parity=None):
    kind, dim = DOMAINS[domain]
    simplex = kind == "T"
    group = cg.build_symmetry_group("simplex" if simplex else "cube", int(dim), "full")
    grid = dict(triangle=triangle_grid, square=square_grid, cube=cube_grid, tetra=tetra_grid)
    structured = simplex and m is None and parity is None
    if domain == 'cube' and m is None:
        points = odd_cube_grid(n, parity)
    elif structured:
        points = simplex_grid(n, int(dim))
    else:
        points = grid[domain](n, m, parity)
    init = cg._initialize_simplex_orbits_from_points if simplex else cg._initialize_cube_orbits_from_points
    orbits = init(points, group)
    count = sum(o.size for o in orbits)
    if structured and count != math.comb(n + int(dim) - 1, int(dim)):
        raise ValueError("Unexpected simplex orbit multiplicities")
    for orbit in orbits:
        orbit.weight_sqrt = 1 / math.sqrt(count)
    return orbits, target_degree(domain, count)


@lru_cache(maxsize=12)
def basis(domain, d):
    kind, dim = DOMAINS[domain]
    cls = cg.SimplexBasis if kind == "T" else cg.CubeBasis
    return cg.prepare_symmetry(cls(int(dim), d), "full")[1]


def weighted_basis(domain, target, k, mode=True):
    """Scale each degree-p projection row by the stage weight, including its derivatives."""
    full = basis(domain, target)
    if k == target:
        return full
    sb = copy.copy(full)
    proj = full._full_sparse_proj.copy()
    degrees = np.sum(full.base_basis.multi_indices, axis=1)
    # Symmetry preserves total degree, so every row belongs to one degree.
    p = degrees[proj.indices[proj.indptr[:-1]]]
    if mode == 'reciprocal':
        weights = 1.0 / np.maximum(1, p - k)
    else:
        weights = np.exp2(np.minimum(0, k - p))
    proj.data *= np.repeat(weights, np.diff(proj.indptr))
    sb._full_sparse_proj = proj
    cols = full._active_indices
    sb._sparse_proj = proj if cols is None else proj[:, cols].tocsr()
    sb._dense_projection = None
    sb._block_groups = None
    sb._value_cache = []
    sb.exact_moments = full.exact_moments * weights
    return sb


def levels(target):
    yield from range(2, target, 2)
    yield target


def stage(sb, orbits, q, budget, wall, teleport=None, barrier=None):
    """Solve LM in moment space via Woodbury with block boundary Hessian."""
    lam = 0.25
    for it in budget:
        r, j, _ = cg.evaluate_residual_and_jacobian(sb, orbits, q)
        if barrier is not None:
            r, j = barrier.append(q, r, j)
        cost, grad, blocks = wall.penalty(orbits, q)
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
                if len(curvature) < len(r):
                    curvature = np.pad(curvature, (0, len(r)-len(curvature)))
                acc = -jt @ cho_solve(factor, curvature)
                if np.linalg.norm(acc) <= .8*np.linalg.norm(v):
                    v += 0.5*acc
            trial = wall.project(q + v, orbits)
            if barrier is not None:
                trial = barrier.project(trial)
            penalty = wall.penalty(orbits, trial)[0]
            if barrier is not None:
                penalty += barrier.cost(trial)
            if penalty < cost:
                rt = cg.evaluate_moment_residual(sb, orbits, trial)
                if penalty + 0.5*(rt @ rt) < cost:
                    q = trial if teleport is None else teleport.packed(trial)
                    jumped = q is not trial
                    if jumped and budget.final:
                        rt = cg.evaluate_moment_residual(sb, orbits, q)
                    budget.accepted(rt, jumped)
                    lam = max(lam/3, 1e-13)
                    break
            lam *= 5
        else:
            break
    return q, it


def describe_method(layout, target, flag):
    """Describe the solver independently of the replay command."""
    lm = 'Levenberg-Marquardt'
    if flag in ('--frequency', '--frequency-ascending'):
        order = 'descending' if flag == '--frequency' else 'ascending'
        solver = (f'The {order} frequency ladder with symmetry-averaged Chebyshev displacement fields. '
                  f'Reduced {lm} optimizes the mode coefficients and square-root orbit weights, '
                  'then all free coordinates and weights at full rank')
    elif flag == '--direct':
        solver = f'The direct {lm} with geodesic acceleration at the target degree'
    else:
        weighting = {
            '--reciprocal': 'reciprocal scaling 1/max(1,p-k)',
            '--weighted': 'exponential scaling 2^min(0,k-p)',
            '--unweighted': 'truncation to degrees p <= k',
        }[flag]
        solver = (f'The moment ladder uses {lm} with geodesic acceleration and square-root orbit weights. '
                  f'At stage k, degree-p moment residuals and derivatives use {weighting}. '
                  'The final stage uses all target moments without scaling')
    label = {'--reciprocal': 'Reziproke Momentenleiter', '--frequency': 'Absteigende Frequenzsuche'}
    prefix = label[flag] + '. ' if flag in label else ''
    return f'{prefix}Full symmetry, {layout}, target degree {target}. {solver}.'


def _attempt(domain, n, m, parity, out, orbits, target, direct=False,
             weighted='reciprocal', frequency=False, teleport_seed=None):
    if direct and frequency:
        raise ValueError('Choose one solver')
    if direct or frequency:
        weighted = False
    wall = AngularBarrier(domain, n)
    teleport = None if teleport_seed is None else WeightTeleport(wall, orbits, teleport_seed)
    q = wall.project(cg.pack_orbit_parameters(orbits), orbits)
    barrier = WeightBarrier(wall, orbits) if teleport is None else None
    if barrier is not None:
        q = barrier.project(q)
    count = sum(o.size for o in orbits)
    record = dict(domain=domain, n=n, m=m, parity=parity, nodes=count, levels=[])
    if frequency:
        from frequency_search import solve_frequency
        d = target
        sb = basis(domain, d)
        q, points, history = solve_frequency(sb, orbits, q, descending=frequency != "ascending",
                                             wall=wall, teleport=teleport, barrier=barrier)
        record['frequency'] = history
        margin = float(sb.base_basis.boundary_distance(points))
        err = history[-1]['residual']
        sol = None
        if q is not None:
            err = float(np.linalg.norm(cg.evaluate_moment_residual(sb, orbits, q)))
            if err < 1e-12 and margin >= 0:
                sol = cg._build_solution_if_positive(sb, orbits, q, err, margin, 'PI')
        record['levels'].append([d, sum(h['iterations'] for h in history), err, margin, sol is not None])
    else:
        for d in ([target] if direct else levels(target)):
            sb = weighted_basis(domain, target, d, weighted) if weighted else basis(domain, d)
            budget = StageBudget(60 if d < target else 250, d == target, teleport)
            q, it = stage(sb, orbits, q, budget, wall, teleport, barrier)
            err = np.linalg.norm(cg.evaluate_moment_residual(sb, orbits, q))
            margin = sb.base_basis.boundary_distance(cg.decode_orbit_representatives(orbits, q)[0])
            sol = None
            record.setdefault('limits', []).append(budget.limit)
            if budget.stopped:
                record['levels'].append([d, it, float(err), float(margin), False])
                break
            if err < 1e-10 and margin >= 0:
                err, q = cg.polish_minimum_norm_gauss_newton(sb, orbits, q, max_steps=budget.limit - it, require_interior=True, wall=wall, weight_barrier=barrier)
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
            rid = f"CA-{DOMAINS[domain]}-{d:02}-{count}-PI-MSYM"
            script = 'code/moment_ladder.py'
            options = '' if m is None else f' --m {m} --parity {parity}'
            layout = (f'{n} equally spaced angular layers, normalized squared sines'
                      if m is None else f'angular lattice {n} x {m}, phase {parity}')
            if domain == 'cube' and m is None:
                options = f' --parity {parity}'
                layout = f'{n} angular rows per axis including cell centers, body-centered phase {parity} closed under axis permutations'
            cmd = f'OPENBLAS_NUM_THREADS=1 python {script} {domain} {n}{options} --degree {target} --out results'
            if frequency:
                flag = '--frequency-ascending' if frequency == 'ascending' else '--frequency'
            elif direct:
                flag = '--direct'
            elif weighted == 'reciprocal':
                flag = '--reciprocal'
            else:
                flag = '--weighted' if weighted else '--unweighted'
            method = describe_method(layout, d, flag) + ' Angular barrier at 1/8 row spacing, projected at 1/16.'
            method += ' Extend the final stage by 50 steps for a 10% residual drop over 50 steps.'
            cmd += ' ' + flag
            if teleport is not None:
                cmd += f' --weight-teleport always --seed {teleport_seed}'
                method += (f' Weight teleportation ({teleport.count} orbit resets) below 1/16 of the'
                           ' theoretical corner weight. Moving orbits get the mean node weight.'
                           ' Only the center gets a random weight.'
                           ' Add 20, 19, ... steps per jump iteration and stop on the 20th.')
            else:
                cmd += ' --weight-teleport off'
                method += ' Weight barrier below 1/8 of the theoretical corner weight, projected at 1/16.'
            write_rule(out/(rid+'.json'), dict(id=rid, family='minimal_fully_symmetric', domain=domain,
                dimension=sb.dimension, degree=d, points=count, quality='PI', origin='found',
                author='OpenAI Codex (AI-assisted)', status='numerical',
                method=method,
                reproduce=dict(script=script, seed=teleport_seed, command=cmd), residual_reported=float(err),
                nodes=sol.nodes.tolist(), weights=weights.tolist()))
    if teleport is not None:
        record.update(teleport_seed=teleport_seed, teleports=teleport.count,
                      jump_steps=teleport.jump_steps, stopped_at_20=teleport.jump_steps >= 20)
    record['target'] = target
    print(json.dumps(record), flush=True)
    return record


def _passes(weight_teleport, seed):
    if seed < 0:
        raise ValueError('seed must be nonnegative')
    if weight_teleport not in ('off', 'fallback', 'always'):
        raise ValueError('unknown weight teleportation mode')
    if weight_teleport != 'always':
        yield None
    if weight_teleport != 'off':
        yield seed


def solve_target(domain, n, m, parity, out, orbits, target, direct=False,
                 weighted='reciprocal', frequency=False, weight_teleport='fallback', seed=1):
    """Retry a single solver from the original grid only after a miss."""
    for attempt_seed in _passes(weight_teleport, seed):
        result = _attempt(domain, n, m, parity, out, orbits, target,
                          direct, weighted, frequency, attempt_seed)
        if result.get('degree') == target:
            break
    return result


def paired_target(domain, n, m, parity, out, orbits, target, trio=False,
                  weight_teleport='fallback', seed=1):
    """Compare all solvers within the first pass that finds a PI rule."""
    from ladder_selection import min_angle, improves
    methods = ('moment', 'frequency', 'direct') if trio else ('moment', 'frequency')
    result = dict(domain=domain, n=n, m=m, parity=parity, target=target,
                  nodes=sum(o.size for o in orbits), angles={})
    with tempfile.TemporaryDirectory() as tmp:
        winner = None
        for attempt_seed in _passes(weight_teleport, seed):
            if attempt_seed is not None:
                result.update(teleport_seed=attempt_seed, teleports={})
            for method in methods:
                folder = Path(tmp)/f'{method}-{attempt_seed}'
                folder.mkdir()
                trial = _attempt(domain, n, m, parity, folder, orbits, target,
                                 frequency=method == 'frequency', direct=method == 'direct',
                                 teleport_seed=attempt_seed)
                if attempt_seed is not None:
                    result['teleports'][method] = trial['teleports']
                if trial.get('degree') != target:
                    continue
                path = next(folder.glob('*.json'))
                angle = min_angle(json.loads(path.read_text()))
                result['angles'][method] = angle
                if angle > 0 and (winner is None or improves(angle, result['angle'])):
                    winner = path
                    result.update(degree=target, solver=method, angle=angle)
            if winner is not None:
                shutil.copyfile(winner, out/winner.name)
                break
    print(json.dumps(result), flush=True)
    return result


def solve(domain, n, m, parity, out, target=None, direct=False, weighted='reciprocal',
          frequency=False, both=False, weight_teleport='fallback', seed=1):
    """Try all positive targets from d-2 through d+1 independently."""
    orbits, center = start(domain, n, m, parity)

    def attempt(degree):
        if both:
            return paired_target(domain, n, m, parity, out, orbits, degree, trio=both == "trio",
                                 weight_teleport=weight_teleport, seed=seed)
        return solve_target(domain, n, m, parity, out, orbits, degree, direct, weighted,
                            frequency, weight_teleport, seed)

    if target is not None:
        return attempt(target)
    results = []
    for degree in range(max(1, center - 2), center + 2):
        result = attempt(degree)
        results.append(result)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', choices=DOMAINS)
    parser.add_argument('n', type=int)
    parser.add_argument('--m', type=int)
    parser.add_argument('--parity', type=int, choices=[0,1])
    parser.add_argument('--degree', type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--reciprocal', dest='weighted', action='store_const', const='reciprocal',
                       help='default moment ladder: scale degree-p residuals and derivatives by 1/max(1,p-k) at stage k')
    modes.add_argument('--weighted', action='store_true', help='include higher moments with weight 2^min(0,k-p)')
    modes.add_argument('--trio', dest='both', action='store_const', const='trio', help='compare both ladders and direct LM')
    modes.add_argument('--both', action='store_true', help='keep the larger minimum face angle from both ladders')
    modes.add_argument('--frequency', action='store_true', help='descending frequency ladder')
    modes.add_argument('--frequency-ascending', dest='frequency', action='store_const',
                       const='ascending', help='legacy ascending frequency ladder')
    modes.add_argument('--unweighted', dest='weighted', action='store_false', help='legacy truncated ladder')
    modes.add_argument('--direct', action='store_true', help='skip intermediate degrees for comparison')
    parser.add_argument('--weight-teleport', choices=('off', 'fallback', 'always'),
                        default='fallback', help='retry only after all selected solvers miss (default),'
                        ' disable with off, or enable from the first step with always')
    parser.add_argument('--seed', type=int, default=1, help='weight teleportation seed (default 1)')
    parser.add_argument('--out', type=Path, required=True)
    parser.set_defaults(weighted='reciprocal')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('seed must be nonnegative')
    odd_cube = args.domain == 'cube' and args.m is None
    if odd_cube:
        if args.n < 1 or args.n % 2 == 0 or (args.n == 1 and args.parity == 1):
            parser.error('cube requires positive odd n and a nonempty phase')
    elif args.n < 2 or (args.m is not None and args.m not in (args.n, args.n+1)):
        parser.error('use n >= 2 and m = n or n+1')
    if args.degree is not None and args.degree < 1:
        parser.error('degree must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.domain in ('triangle', 'tetra'):
        if args.m is None and args.parity is None:
            solve(args.domain, args.n, None, None, args.out, args.degree, args.direct, args.weighted, args.frequency, args.both, args.weight_teleport, args.seed)
            raise SystemExit(0)
        if args.m is None or args.parity is None:
            parser.error("legacy simplex starts require both --m and --parity")
    if odd_cube:
        phases = [args.parity] if args.parity is not None else range(min(2, args.n))
        for phase in phases:
            dest = args.out / f"cube-{args.n}-phase-{phase}"
            dest.mkdir(exist_ok=True)
            solve('cube', args.n, None, phase, dest, args.degree, args.direct, args.weighted, args.frequency, args.both, args.weight_teleport, args.seed)
        raise SystemExit(0)
    for m in [args.m] if args.m else [args.n]:
        for phase in [args.parity] if args.parity is not None else [0,1]:
            dest = args.out / f"{args.domain}-{args.n}-{m}-{phase}"
            dest.mkdir(exist_ok=True)
            solve(args.domain, args.n, m, phase, dest, args.degree, args.direct, args.weighted, args.frequency, args.both, args.weight_teleport, args.seed)
