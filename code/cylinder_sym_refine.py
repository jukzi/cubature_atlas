"""Refine D4 cylinder rules with physical polar bounds; drop/demote whole orbits."""
import argparse, math, shlex, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import rotsolve as r
from cylinder_sym_high import Basis
from round_volume_warm import verify
from rule_io import load_rule, dumps_rule

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--degree', type=int, help='Refit at a lower degree rather than the source degree')
    ap.add_argument('--spread', type=float, default=1e-06)
    ap.add_argument('--polish-only', action='store_true')
    ap.add_argument('--k', type=int, choices=(2, 4), default=4)
    ap.add_argument('--source', required=True)
    ap.add_argument('--seconds', type=int, default=100)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=20261230)
    a = ap.parse_args()
    t0 = time.monotonic()
    rng = np.random.default_rng(a.seed)
    src = load_rule(a.source)
    n = a.degree if a.degree is not None else src['degree']
    if n > src['degree']:
        ap.error('degree must not exceed the source degree')
    k = a.k
    b = Basis(n, k)
    reps = {}
    for (x, y, z), w in zip(src['nodes'], src['weights']):
        x, y = sorted((abs(x), abs(y)), reverse=True) if k == 4 else (abs(x), abs(y))
        z = abs(z)
        reps[round(x, 10), round(y, 10), round(z, 10)] = (x, y, z, w)
    groups = {s: [] for s in ('gen', 'ringA', 'ringB', 'eqgen', 'eqA', 'eqB', 'axis', 'origin')}
    for x, y, z, w in reps.values():
        radial = np.hypot(x, y)
        theta = np.arctan2(y, x)
        equ = abs(z) < 1e-10
        if radial < 1e-10:
            t = 'origin' if equ else 'axis'
        elif abs(y) < 1e-10:
            t = 'eqA' if equ else 'ringA'
        elif abs(x - y) < 1e-10 if k == 4 else abs(x) < 1e-10:
            t = 'eqB' if equ else 'ringB'
        else:
            t = 'eqgen' if equ else 'gen'
        groups[t].append([radial, z, theta, np.sqrt(w / (2 * math.pi))])

    def pack(g):
        s = r.Structure('cylinder', k, True, True, [(t, len(q)) for t, q in g.items()])
        Q = np.array([p for q in g.values() for p in q])
        return (s, Q)

    def fit(g):
        s, Q = pack(g)
        nr, nz, nt = (len(s.ir), len(s.iz), len(s.it))
        if s.nshape + len(s.orbits) < b.E - 2:
            return None
        target = np.zeros(b.E)
        target[0] = 1.0

        def geom(u):
            p = np.zeros_like(Q)
            p[s.ir, 0] = u[:nr]
            p[s.iz, 1] = u[nr:nr + nz]
            p[s.it, 2] = u[nr + nz:nr + nz + nt]
            p[:, 3] = u[s.nshape:]
            p[[i for i, t in enumerate(s.orbits) if t in ('ringB', 'eqB')], 2] = math.pi / k
            return p

        def fun(u):
            P = geom(u)
            return b(*P[:, :3].T, False)[0] @ (s.size * P[:, 3] ** 2) - target

        def jac(u):
            P = geom(u)
            V, Vr, Vz, Vt = b(*P[:, :3].T, True)
            f = s.size * P[:, 3] ** 2
            return np.hstack([Vr[:, s.ir] * f[s.ir], Vz[:, s.iz] * f[s.iz], Vt[:, s.it] * f[s.it], V * (2 * s.size * P[:, 3])])
        lo = np.r_[np.full(nr + nz, a.spread), np.full(nt, a.spread), np.full(len(Q), 1e-05)]
        hi = np.r_[np.full(nr + nz, 1 - 1e-05), np.full(nt, math.pi / k - a.spread), np.full(len(Q), 1.0)]
        u = np.clip(np.r_[Q[s.ir, 0], Q[s.iz, 1], Q[s.it, 2], Q[:, 3]], lo + 1e-10, hi - 1e-10)
        opt = least_squares(fun, u, jac=jac, bounds=(lo, hi), x_scale='jac', max_nfev=500 if a.polish_only else 170, gtol=1e-14, ftol=1e-14, xtol=1e-14)
        residual = max(abs(opt.fun))
        print('fit', s.N, residual, flush=True)
        if residual > 2e-12:
            return None
        # Correct the last floating-point residual without a trust-region
        # termination threshold; accept improvements only inside the bounds.
        u = opt.x.copy()
        for _ in range(5):
            f = fun(u)
            delta = np.linalg.lstsq(jac(u), -f, rcond=1e-12)[0]
            v = u + delta
            if np.any(v < lo) or np.any(v > hi) or np.linalg.norm(fun(v)) >= np.linalg.norm(f):
                break
            u = v
        P = geom(u)
        q = P.copy()
        q[:, :2] = np.arcsin(q[:, :2])
        X, ix = s.nodes(np.r_[q[s.ir, 0], q[s.iz, 1], q[s.it, 2], q[:, 3]])
        W = P[ix, 3] ** 2 * 2 * math.pi
        ok, mono, margin = verify('cylinder', n, np.array(X), W)
        if not ok:
            return None
        g = {t: [P[i].tolist() for i, T in enumerate(s.orbits) if t == T] for t in groups}
        rid = f'CA-Y3-{n:02d}-{s.N}-PI-MSYM'
        d = {k: v for k, v in src.items() if k not in ('proof', 'symmetry', 'copied_from', 'interpolation', 'embedded', 'embedding', 'interpolation_degree', 'interpolation_condition')}
        d.update(id=rid, degree=n, points=s.N, nodes=X, weights=W.tolist(), status='numerical', method='Physical polar constrained orbit deletion and demotion. ' + src['method'], reproduce=dict(script='code/cylinder_sym_refine.py', seed=src.get('reproduce', {}).get('seed', a.seed), command=src['reproduce']['command'] + ' && python code/cylinder_sym_refine.py ' + shlex.join(sys.argv[1:])), residual_reported=mono)
        out = Path(a.out)
        out.mkdir(exist_ok=True, parents=True)
        (out / (rid + '.json')).write_text(dumps_rule(d))
        print('accepted', rid, mono, margin, flush=True)
        return g
    g = groups
    if a.polish_only:
        fit(g)
        return
    while time.monotonic() - t0 < a.seconds:
        s, Q = pack(g)
        candidates = []
        for t, q in g.items():
            for i, p in enumerate(q):
                candidates.append((p[3] ** 2, s.N - r.orbit_size(t, k, True, True), t, i, None))
                for dem in {'gen': ['ringA', 'ringB', 'eqgen'], 'ringA': ['eqA', 'axis'], 'ringB': ['eqB', 'axis'], 'eqgen': ['eqA', 'eqB'], 'axis': ['origin']}.get(t, []):
                    if dem == 'origin' and g[dem]:
                        continue
                    candidates.append((p[3] ** 2 * 0.8, s.N - r.orbit_size(t, k, True, True) + r.orbit_size(dem, k, True, True), t, i, dem))
        candidates.sort()
        good = False
        for _, _, t, i, dem in candidates:
            if time.monotonic() - t0 > a.seconds:
                break
            gg = {k: [p.copy() for p in q] for k, q in g.items()}
            p = gg[t].pop(i)
            if dem:
                p[3] *= math.sqrt(r.orbit_size(t, k, True, True) / r.orbit_size(dem, k, True, True))
                gg[dem].append(p)
            cand = fit(gg)
            if cand:
                g = cand
                good = True
                break
        if not good:
            break
if __name__ == '__main__':
    main()
