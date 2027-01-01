"""Partial ball embedding from fixed upper O_h orbits and free lower strata."""
import argparse, itertools, math, shlex, time
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from ball_symmetric_search import Orbit, System, TYPES, VOLUME, exact_moment, orbits_of, pack, expand, margin, moment_residual
from rule_io import load_rule, write_rule
from embedding import validate
from gaussian_equal_row_newton import replay_seeds

def whiten(sys):
    E = sys.E.astype(int)
    G = np.array([[np.mean([exact_moment(tuple(a + b)) for b in itertools.permutations(f)]) for f in E] for a in E])
    return solve_triangular(cholesky(G, lower=True), np.eye(len(E)), lower=True)

def main(a):
    high, low = (load_rule(a.high), load_rule(a.low))
    q = high['degree']
    H = high['points']
    assert q == low['degree'] + 2
    x = np.array(high['nodes'])
    w = np.array(high['weights'])
    h = orbits_of(x, w)
    l = orbits_of(low['nodes'], low['weights'])
    rng = np.random.default_rng(a.seed)
    end = time.monotonic() + a.seconds
    cap = a.cap
    best = np.inf
    a.out.mkdir(exist_ok=True, parents=True)
    sys = System(q - 2)
    C = whiten(sys)
    hs = np.array([TYPES[o.kind][2] for o in h])
    ls = np.array([TYPES[o.kind][2] for o in l])
    # Share the centre whenever the higher rule contains it.
    ctr = [i for i, o in enumerate(h) if o.kind == 'center']
    noncent = [j for j, o in enumerate(l) if o.kind != 'center' or not ctr]
    ntry = 0
    while time.monotonic() < end:
        omit = rng.choice(noncent, rng.integers(1, min(4, len(noncent)) + 1), replace=False)
        use = [j for j in noncent if j not in omit]
        chosen = list(ctr)
        for j in omit:
            same = [i for i, o in enumerate(h) if o.kind == l[j].kind and i not in chosen]
            if same and rng.random() < 0.85:
                chosen.append(min(same, key=lambda i: np.linalg.norm(h[i].params - l[j].params)))
        others = [i for i in range(len(h)) if i not in chosen]
        rng.shuffle(others)
        for i in others[:rng.integers(1, 8)]:
            if sum(hs[chosen]) + hs[i] + sum(ls[use]) < H:
                chosen.append(i)
        K = sum(hs[chosen]) + sum(ls[use])
        U = H + sum(ls[use])
        if K >= H or U >= cap:
            continue
        orbs = [Orbit(h[i].kind, h[i].params, h[i].weight * rng.uniform(0.1, 0.8)) for i in chosen] + [Orbit(l[j].kind, l[j].params, l[j].weight) for j in use]
        z = pack(orbs)
        scale = np.concatenate([np.r_[TYPES[o.kind][2], np.ones(len(o.params))] for o in orbs])
        # Selected upper coordinates are fixed; only their lower weights may move.
        free = []
        offset = 0
        for i, o in enumerate(orbs):
            free.append(offset)
            if i >= len(chosen):
                free.extend(range(offset + 1, offset + 1 + len(o.params)))
            offset += 1 + len(o.params)
        free = np.array(free)
        if len(free) < len(sys.E):
            continue
        z *= scale
        lo = np.full(len(z), 1e-12)
        hi = np.full(len(z), 1.0)
        assert np.all(z > lo) and np.all(z < hi)
        limit = min(end, time.monotonic() + 3)
        cache = None

        def ev(v, jac=False):
            nonlocal cache
            if time.monotonic() > limit:
                raise TimeoutError
            if cache is None or not np.array_equal(cache[0], v):
                zz = z.copy()
                zz[free] = v
                zz /= scale
                r = C @ sys.residual(zz, orbs)
                J = (C @ sys.jacobian(zz, orbs))[:, free] / scale[free]
                cache = (v.copy(), r, J)
            return cache[2] if jac else cache[1]
        ntry += 1
        try:
            fit = least_squares(ev, z[free], jac=lambda v: ev(v, True), bounds=(lo[free], hi[free]), x_scale='jac', max_nfev=300, gtol=1e-13, ftol=1e-13, xtol=1e-13)
        except TimeoutError:
            continue
        res = np.max(abs(fit.fun))
        best = min(best, res)
        print(ntry, H, int(K), int(U), res, flush=True)
        if res > 2e-10:
            continue
        zz = z.copy()
        zz[free] = fit.x
        zz /= scale
        fit_orbs = [Orbit(o.kind, p, weight) for o, (weight, p) in zip(orbs, sys.unpack(orbs, zz))]
        y, v = expand(fit_orbs)
        ds, ix = cKDTree(x).query(y)
        shared = ds < 1e-10
        if sum(shared) != sum(hs[chosen]) or len(y) != K:
            continue
        y[shared] = x[ix[shared]]
        loerr = moment_residual('ball', q - 2, y, v)
        defect = moment_residual('ball', q - 1, y, v)
        if loerr > 2e-12 or defect < 1e-10 or min(v) < 1e-08 or (margin('ball', y) < 1e-07) or (cKDTree(y).query(y, k=2)[0][:, 1].min() < 0.0001):
            continue
        rid = f'CA-B3-{q:02d}-{H}-PI-EMB'
        old = high.get('reproduce', {})
        cmd = shlex.join(['python', 'code/embedded_ball_orbit_reduce.py', '--high', str(a.high), '--low', str(a.low), '--seconds', str(a.seconds), '--cap', str(a.cap), '--seed', str(a.seed), '--out', 'results'])
        rec = dict(id=rid, family='embedded', domain='ball', dimension=3, degree=q, points=H, quality='PI', status='proposed', origin='found', author='Cubature Atlas numerical search', method='Positive lower-only octahedral orbit reduction with fixed upper strata and normalized Gram-whitened invariant moments. ' + high.get('method', ''), reproduce=dict(script='code/embedded_ball_orbit_reduce.py', seed=replay_seeds(old.get('seed'), a.seed), command=(old['command'] + ' && ' if old.get('command') else '') + cmd), nodes=x.tolist(), weights=w.tolist(), embedding=dict(degree=q - 2, points=int(K), weights=sorted([[int(i), float(vv)] for i, vv in zip(ix[shared], v[shared])]), extra_nodes=np.c_[y[~shared], v[~shared]].tolist(), status='found', quality='PI'))
        errors = validate(rec)
        if errors:
            print('invalid', errors, flush=True)
            continue
        write_rule(a.out / (rid + '.json'), rec)
        cap = U
        print('FOUND', rid, int(K), int(U), loerr, defect, flush=True)
    print('best', best, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--high', type=Path, required=True)
    p.add_argument('--low', type=Path, required=True)
    p.add_argument('--cap', type=int, default=333)
    p.add_argument('--seconds', type=int, default=100)
    p.add_argument('--seed', type=int, default=2801)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
