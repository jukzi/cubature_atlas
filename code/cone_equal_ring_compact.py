"""Small cone ring layouts varying even polygon orders and axial singletons."""
import argparse, sys, time, math, itertools, shlex
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from cone_equal_rings import fit
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule, rule_symmetry_key
from rule_io import write_rule
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--seed', type=int, default=2703)
args = parser.parse_args()
rng = np.random.default_rng(args.seed)
out = args.out
out.mkdir(exist_ok=True, parents=True)
for q, target, limit in [(5, 33, 24), (6, 60, 24), (7, 75, 25), (8, 110, 24), (9, 155, 25)]:
    end = time.monotonic() + limit
    mfull = 2 * (q // 2 + 1)
    E = sum((q - 2 * j + 1 for j in range(q // 2 + 1))) - 1
    nmin = int(math.ceil(E / 2))
    layouts = []
    for k4 in range(0, nmin + 6):
        for kh in range(0, nmin + 6):
            for axes in range(1, 2 * q + 1):
                N = k4 * 4 + kh * mfull + axes
                if N >= target or N < q * 3 or k4 + kh < 3 or (2 * (k4 + kh) + axes < E + (q - 3 if k4 else 0)):
                    continue
                layouts.append((N, k4, kh, axes))
    layouts.sort()
    n = 0
    best = target
    low = np.inf
    while time.monotonic() < end:
        eligible = [x for x in layouts if x[0] < best]
        if not eligible:
            break
        N, k4, kh, axes = eligible[rng.integers(len(eligible))]
        n += 1
        ct = np.r_[np.full(k4, 4), np.full(kh, mfull), np.ones(axes, dtype=int)]
        ph = np.where(ct > 1, rng.integers(0, 2, len(ct)) * np.pi / ct, 0.0)
        if k4:
            ph[:k4] = rng.permutation(np.arange(k4) % 2) * np.pi / 4
        X, e = fit(q, ct, ph, rng, min(end, time.monotonic() + 0.8))
        low = min(low, e)
        if X is None or e > 1e-11:
            continue
        pts = np.concatenate([np.c_[a * z * np.cos(theta + 2 * np.pi * np.arange(k) / k), a * z * np.sin(theta + 2 * np.pi * np.arange(k) / k), np.full(k, z)] for (a, z), theta, k in zip(X, ph, ct)])
        W = np.full(N, math.pi / (3 * N))
        ok, mono, margin = verify('cone', q, pts, W)
        sep = cKDTree(pts).query(pts, k=2)[0][:, 1].min()
        rid = f'CA-K3-{q:02d}-{N}-PI-EQW'
        r = dict(id=rid, domain='cone', family='equal_weights', dimension=3, degree=q, points=N, quality='PI', origin='found', status='proposed', author='ChatGPT (AI-assisted)', method=f'Equal-mass D2 regular horizontal polygon rings with orders {ct.tolist()}, exact harmonic cancellation, compact mixed layout search.', reproduce=dict(script='code/cone_equal_ring_compact.py', seed=args.seed, command='python code/cone_equal_ring_compact.py ' + shlex.join(sys.argv[1:])), nodes=pts.tolist(), weights=W.tolist())
        if not (ok and mono < 1e-13 and (sep > 1e-05) and (margin > 1e-07) and best_symmetric_rule(r)):
            continue
        best = N
        print('ACCEPT', rid, e, mono, margin, sep, rule_symmetry_key(r), ct.tolist(), flush=True)
        r.pop('_symkey', None)
        write_rule(out / (rid + '.json'), r)
    print('degree', q, 'attempts', n, 'target', target, 'best', best, 'low', low, flush=True)
