"""Concentric fully symmetric equal-weight four-ball rules.

The squared radius follows Beta(2,1). Each orbit is parameterized by a
single radius and positive relative squared-coordinate gaps. A normalized
Gram-whitened invariant moment fit with analytic derivatives holds the
node weight fixed; rows may use the complete stored compact layout only
through rounded initial guesses, followed by a fresh solve.
"""
import argparse
import itertools
import math
from pathlib import Path
import shlex
import sys
import time
import numpy as np
from numba import njit
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from rule_io import load_rule, write_rule
import build_atlas as atlas
from verify_4d import radial_moment
from gaussian_symmetric_search import orbit_types, orbit_size
VOL = math.pi ** 2 / 2
REPLAY = {7: (((1,), (1,), (1,), (2,), (4,), (4,)), [0.84781, 0.3372, 0.26653, 0.87358, 0.8249, 0.47229]), 15: (((2, 2), (2, 1), (2, 1), (2, 1), (1,), (1,), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (2, 2), (4,), (4,), (2,), (2,), (2,), (2,), (2,), (2, 1), (3,), (3, 1), (3, 1), (2, 2), (2, 2), (2, 2)), [0.3646415264, 0.8793463296, 0.7408979331, 1.3702410409, 0.3868043328, 1.0346222358, 0.6363400679, 0.7377491456, 0.9610844809, 0.7732405948, 0.5141781367, 1.6290623657, 0.2929129766, 1.1805117419, 0.7707612381, 2.2521229474, 0.4815463458, 1.7371866667, 0.7228488361, 0.4812306146, 0.9576079089, 1.2785386034, 0.9571556367, 1.542007071, 0.788582511, 0.9459252669, 0.8134407034, 0.9274347667, 0.1337642913, 0.1199708611, 0.122616735, 0.9432622058, 0.667575933, 0.8513804354, 0.9441871936, 2.2863777558, 0.7934180525, 2.1241249675, 0.7059208225, 1.4830518747, 0.5137979619, 1.7411581131, 0.753914035, 1.2887993125]), 9: (((1,), (1,), (1,), (2,), (4,), (4,), (2,), (3,), (1, 1), (3, 1)), [0.86125523, 0.67612312, 0.02935979, 0.48621411, 0.50472042, 0.45685486, 0.87884684, 0.82567987, 0.42427496, 0.69355561, 0.90415324, 1.6627771])}

def rows(q):
    return np.array([a for a in itertools.combinations_with_replacement(range(q // 2 + 1), 4) if sum(a) <= q // 2], dtype=int)[np.argsort([sum(a) for a in itertools.combinations_with_replacement(range(q // 2 + 1), 4) if sum(a) <= q // 2], kind='stable')]

def transform(q, E):
    target = np.array([float(radial_moment(tuple(2 * a), False)) for a in E])
    G = np.empty((len(E), len(E)))
    for i, a in enumerate(E):
        for j in range(i + 1):
            b = E[j]
            G[i, j] = G[j, i] = np.mean([float(radial_moment(tuple(2 * (a + bb)), False)) for bb in set(itertools.permutations(b))])
    scale = 1 / np.sqrt(np.diag(G))
    G = scale[:, None] * G * scale
    L = cholesky(G, lower=True)
    return (target, solve_triangular(L, np.diag(scale), lower=True))

def expand(shape, z):
    a = [0.0] * (4 - sum(shape))
    for k, v in zip(shape, z):
        a.extend([v] * k)
    return np.asarray(sorted({tuple((x * s for x, s in zip(b, sgn))) for b in set(itertools.permutations(a)) for sgn in itertools.product((-1, 1), repeat=4)}))

@njit(cache=True)
def moment_kernel(z, E, groups, offsets, mults, weights):
    M = len(E)
    N = len(z)
    f = np.zeros(M)
    J = np.zeros((M, N))
    for i in range(len(weights)):
        start = offsets[i]
        end = offsets[i + 1]
        k = end - start
        if k == 0:
            f[0] += weights[i]
            continue
        r = z[start]
        gap = np.ones(k)
        for a in range(1, k):
            gap[a] = math.exp(z[start + a])
        cumulative = np.cumsum(gap)
        total = 0.0
        for a in range(k):
            total += mults[i, a] * cumulative[a]
        t = r * cumulative / total
        D = np.zeros((k, k))
        D[:, 0] = cumulative / total
        for a in range(1, k):
            s = 0.0
            for b in range(a, k):
                s += mults[i, b] * gap[a]
            for b in range(k):
                D[b, a] = r * ((gap[a] if b >= a else 0) * total - cumulative[b] * s) / (total * total)
        U = np.empty((k + 1, 9))
        U[:, 0] = 1.0
        for deg in range(1, 9):
            U[0, deg] = 0.0
            for a in range(k):
                U[a + 1, deg] = U[a + 1, deg - 1] * t[a]
        mass = weights[i] / 24.0
        for m in range(M):
            for p in range(24):
                prod = 1.0
                for ax in range(4):
                    prod *= U[groups[i, p, ax], E[m, ax]]
                f[m] += mass * prod
                for ax in range(4):
                    g = groups[i, p, ax]
                    e = E[m, ax]
                    if e == 0 or g == 0:
                        continue
                    d = e * U[g, e - 1] * mass
                    for b in range(4):
                        if b != ax:
                            d *= U[groups[i, p, b], E[m, b]]
                    for a in range(k):
                        J[m, start + a] += d * D[g - 1, a]
    return (f, J)

class System:

    def __init__(self, q):
        self.q = q
        self.E = rows(q)
        self.target, self.C = transform(q, self.E)

    def fit(self, layout, start, limit=220, mass_override=None):
        offsets = np.r_[0, np.cumsum(list(map(len, layout)))]
        groups = np.zeros((len(layout), 24, 4), int)
        mults = np.zeros((len(layout), 4), int)
        sizes = np.array([orbit_size(4, p) for p in layout])
        perm = list(itertools.permutations(range(4)))
        for i, p in enumerate(layout):
            labels = np.array([0] * (4 - sum(p)) + [j + 1 for j, c in enumerate(p) for _ in range(c)])
            groups[i] = labels[np.asarray(perm)]
            mults[i, :len(p)] = p
        weights = sizes / sizes.sum() if mass_override is None else np.asarray(mass_override)

        def ev(z, jac=False):
            f, J = moment_kernel(z, self.E, groups, offsets, mults, weights)
            return self.C @ J if jac else self.C @ (f - self.target)
        lo = np.full(len(start), -8.0)
        hi = np.full(len(start), 8.0)
        active = offsets[:-1][np.diff(offsets) > 0]
        lo[active] = 1e-07
        hi[active] = 1 - 1e-07
        start = np.clip(start, lo + 1e-09, hi - 1e-09)
        fit = least_squares(ev, start, jac=lambda z: ev(z, True), bounds=(lo, hi), max_nfev=limit, ftol=1e-13, xtol=1e-13, gtol=1e-13)
        err = float(max(abs(fit.fun)))
        return (err, fit.x)

    def nodes(self, layout, x):
        nodes = []
        i = 0
        for p in layout:
            k = len(p)
            if k == 0:
                nodes.append(np.zeros((1, 4)))
                continue
            g = np.r_[1.0, np.exp(x[i + 1:i + k])]
            t = np.cumsum(g)
            t *= x[i] / np.dot(p, t)
            nodes.append(expand(p, np.sqrt(t)))
            i += k
        return np.vstack(nodes)

def start_random(layout, rng):
    vals = []
    order = rng.permutation(len(layout))
    for i, p in enumerate(layout):
        if not p:
            continue
        r = np.sqrt((order[i] + 0.5) / len(layout))
        vals.extend([r, *rng.normal(0, 1, len(p) - 1)])
    return np.array(vals)

def parameterize(nodes, weights):
    groups = {}
    for x, w in zip(nodes, weights):
        key = tuple(np.round(np.sort(np.abs(x)), 10))
        groups.setdefault(key, []).append(w / VOL)
    out = []
    for key, ws in groups.items():
        a = np.array(key)
        v = []
        for t in a:
            if t < 1e-10:
                continue
            if len(v) and abs(t - v[-1][0]) < 1e-08:
                v[-1][1] += 1
            else:
                v.append([t, 1])
        p = tuple((c for _, c in v))
        if orbit_size(4, p) != len(ws):
            continue
        y = np.array([t for t, c in v]) ** 2
        if len(y):
            g = np.diff(np.r_[0.0, y])
            z = np.r_[np.dot(p, y), np.log(g[1:] / g[0])]
        else:
            z = np.array([])
        out.append((p, z, sum(ws)))
    return out

def save(X, q, args, start, layout, method):
    N = len(X)
    w = np.full(N, VOL / N)
    rid = f'CA-B4-{q:02d}-{N}-PI-EQW'
    r = dict(id=rid, domain='hyperball', dimension=4, family='equal_weights', degree=q, points=N, quality='PI', origin='found', status='proposed', author='ChatGPT', method=method, reproduce=dict(script='code/hyperball_shell_equal.py', seed=args.seed, command=f'python code/hyperball_shell_equal.py --degree {q} --seed {args.seed} --seconds {args.seconds} --cap {args.cap}' + (' --replay' if getattr(args, 'replay', False) else '') + ' --out results'), nodes=X.tolist(), weights=w.tolist())
    raw = atlas.moment_residual(r['domain'], q, X, w)
    sep = pdist(X).min()
    margin = 1 - np.linalg.norm(X, axis=1).max()
    if raw > 1e-11 or sep < 0.002 or margin < 1e-07 or (atlas.rule_symmetry_key(r) != 'full'):
        return False
    args.out.mkdir(parents=True, exist_ok=True)
    write_rule(args.out / (rid + '.json'), r)
    np.savez(args.out / (rid + '.npz'), layout=np.array([','.join(map(str, p)) for p in layout]), start=start)
    print('FOUND', rid, 'raw', raw, 'sep', sep, 'margin', margin, 'radii', len(np.unique(np.round(np.linalg.norm(X, axis=1), 10))), flush=True)
    return True

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degree', type=int, required=True)
    p.add_argument('--seed', type=int, default=2807)
    p.add_argument('--seconds', type=int, default=30)
    p.add_argument('--cap', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--replay', action='store_true', help='Replay the recorded compact shell layout, without a source rule file')
    a = p.parse_args()
    q = a.degree
    rng = np.random.default_rng(a.seed)
    end = time.monotonic() + a.seconds
    S = System(q)
    cap = a.cap
    need = len(S.E) - 1
    print('degree', q, 'eqs', need, flush=True)
    if a.replay:
        layout, start = REPLAY[q]
        e, z = S.fit(layout, start, 500)
        X = S.nodes(layout, z)
        if e >= 1e-10 or not save(X, q, a, z, layout, 'Equal-weight full B4 concentric shell orbits; Beta(2,1) squared-radius moments and Gram-whitened invariant moments with analytic Jacobian.'):
            raise RuntimeError(f'Replay failed: {e:.3g}')
        return
    types = [p for p in orbit_types(4) if orbit_size(4, p) <= max(32, cap // 3)]
    pure = [(1,), (2,), (3,), (4,)]
    sources = sorted(Path('rules/atlas/sym/PI/hyperball').glob(f'CA-B4-{q:02d}-*-PI-MSYM.json'), key=lambda p: int(p.stem.split('-')[3]))
    starts = []
    tried = set()
    if sources:
        rule = load_rule(sources[0])
        base = parameterize(rule['nodes'], rule['weights'])
        for target in np.linspace(0.92 * cap, 0.55 * cap, 10, dtype=int):
            layout = []
            z = []
            for p, x, w in base:
                if not p:
                    if w * target > 0.6:
                        layout.append(p)
                    continue
                count = int(round(w * target / orbit_size(4, p)))
                for j in range(max(1, count)):
                    layout.append(p)
                    z.extend(x + rng.normal(0, 0.01, len(p)))
            starts.append((tuple(layout), np.array(z)))
    for it in range(8000):
        if time.monotonic() > end:
            break
        if starts:
            layout, z = starts.pop(0)
        else:
            if q <= 7 and it < 180:
                k = rng.integers(max(need, 3), max(need + 3, 7))
                layout = [pure[j] for j in rng.integers(0, 4, k)]
            else:
                k = rng.integers(max(3, (need + 1) // 2), need + 3)
                prob = np.array([orbit_size(4, p) ** (-0.6) for p in types])
                prob /= prob.sum()
                layout = [types[j] for j in rng.choice(len(types), k, p=prob)]
            if rng.random() < 0.3 and () not in layout:
                layout.append(())
            if layout.count(()) > 1:
                continue
            layout = tuple(sorted(layout))
            z = start_random(layout, rng)
        N = sum((orbit_size(4, p) for p in layout))
        if N > cap or layout in tried or sum(map(len, layout)) < need or (max(map(sum, layout)) < min(4, q // 2)):
            continue
        if q >= 9 and all((len(p) < 2 for p in layout)):
            continue
        tried.add(layout)
        best = 1.0
        for j in range(3):
            if time.monotonic() > end:
                break
            e, zfit = S.fit(layout, z if j == 0 else start_random(layout, rng))
            best = min(e, best)
            if e < 1e-11:
                X = S.nodes(layout, zfit)
                if save(X, q, a, zfit, layout, 'Equal-weight full B4 concentric shell orbits; Beta(2,1) squared-radius moments and Gram-whitened invariant moments with analytic Jacobian.'):
                    cap = N - 1
                    offs = np.r_[0, np.cumsum(list(map(len, layout)))]
                    for ii in range(len(layout)):
                        starts.append((layout[:ii] + layout[ii + 1:], np.r_[zfit[:offs[ii]], zfit[offs[ii + 1]:]]))
                    break
        print('try', N, layout, best, flush=True)
if __name__ == '__main__':
    main()
