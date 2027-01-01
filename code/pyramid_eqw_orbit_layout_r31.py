"""Enumerate independent D4 orbit layouts with equal weights."""
import argparse
import shlex
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pyramid_fixed_orbit_refit import System, fit, orbits, V, atlas, write_rule

def orbit_layouts(N, degree, equations):
    layouts = []
    for c in range(N + 1):
        for a in range((N - c) // 4 + 1):
            for d in range((N - c - 4 * a) // 4 + 1):
                rem = N - c - 4 * (a + d)
                if rem < 0 or rem % 8:
                    continue
                g = rem // 8
                if c + 2 * (a + d) + 3 * g < equations or a + d + g == 0:
                    continue
                if degree >= 4 and d + g == 0:
                    continue
                layouts.append((c, a, d, g))
    layouts.sort(key=lambda t: (t[0], -t[3], abs(t[1] - t[2])))
    return layouts

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--degree', type=int, required=True)
    p.add_argument('--min', type=int, required=True)
    p.add_argument('--max', type=int, required=True)
    p.add_argument('--seconds', type=int, default=80)
    p.add_argument('--seed', type=int, default=31031)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--spread', action='store_true')
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    system = System(args.degree)
    deadline = time.monotonic() + args.seconds
    args.out.mkdir(exist_ok=True, parents=True)
    for N in range(args.min, args.max + 1):
        layouts = orbit_layouts(N, args.degree, system.K - 1)
        if not layouts:
            continue
        tN = time.monotonic()
        budget = min(7, args.seconds / (args.max - args.min + 1))
        for attempt in range(5):
            for layout in layouts:
                if time.monotonic() > min(deadline, tN + budget):
                    break
                c, a, d, g = layout
                rows = []
                for typ, ct in enumerate(layout):
                    for i in range(ct):
                        z = 1 - (1 - rng.uniform(0.025, 0.975)) ** (1 / 3)
                        b = rng.uniform(0.15, 0.95) if typ else 0
                        aa = 0 if typ <= 1 else b if typ == 2 else b * rng.uniform(0.1, 0.9)
                        rows.append([aa, b, z, [1, 4, 4, 8][typ] * V / N])
                rows = np.asarray(rows)
                print('degree', args.degree, 'N', N, 'layout', layout, 'attempt', attempt, flush=True)
                res = fit(system, rows, 'EQW', min(deadline, time.monotonic() + 2), 250, True)
                if res is None:
                    continue
                rows, X, W = res
                rid = f'CA-P3-{args.degree:02d}-{N}-PI-SEQW'
                assert len(X) == N
                if args.spread:
                    srng = np.random.default_rng(54321)
                    base = orbits(X, W)
                    best = cKDTree(X).query(X, k=2)[0][:, 1].min()
                    for i in range(20):
                        rr = base.copy()
                        rr[:c, 2] = np.clip(rr[:c, 2] + srng.normal(0, 0.04, c), 0.005, 0.95)
                        trial = fit(system, rr, 'EQW', min(deadline, time.monotonic() + 3), 400, True)
                        if trial is None:
                            continue
                        _, XX, WW = trial
                        sep = cKDTree(XX).query(XX, k=2)[0][:, 1].min()
                        if sep > best:
                            best, X, W = (sep, XX, WW)
                        if best > 0.015:
                            break
                cmd = shlex.join(['python', 'code/pyramid_eqw_orbit_layout_r31.py', '--degree', str(args.degree), '--min', str(args.min), '--max', str(args.max), '--seconds', str(args.seconds), '--seed', str(args.seed), '--out', str(args.out)])
                if args.spread:
                    cmd += ' --spread'
                rule = dict(id=rid, domain='pyramid', degree=args.degree, dimension=3, points=N, family='symmetric_equal_weights', quality='PI', symmetry='full', origin='found', status='proposed', author='Cubature Atlas numerical search', method=f'Independent full-D4 equal-weight orbit layout search, fixed mass per node. Centre/axis/diagonal/generic layout {layout}. Orthogonal collapsed moment fit, positive gap.', reproduce=dict(script='code/pyramid_eqw_orbit_layout_r31.py', command=cmd, seed=[args.seed, 54321] if args.spread else args.seed), nodes=X.tolist(), weights=W.tolist())
                write_rule(args.out / (rid + '.json'), rule)
                print('Accepted', rid, 'stock', atlas.moment_residual('pyramid', args.degree, X, W), 'margin', atlas.margin('pyramid', X), 'sep', cKDTree(X).query(X, k=2)[0][:, 1].min(), flush=True)
                return
            if time.monotonic() > min(deadline, tN + budget):
                break
        if time.monotonic() > deadline:
            break
if __name__ == '__main__':
    main()
