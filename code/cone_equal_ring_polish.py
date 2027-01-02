"""Refit exact horizontal regular ring geometry after small near-collision perturbations."""
import argparse, collections, shlex, time, math, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from cone_equal_rings import fit
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule
from rule_io import load_rule, write_rule
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--seed', type=int, default=2705)
p.add_argument('--seconds', type=int, default=12)
args = p.parse_args()
r = load_rule(args.source)
q = r['degree']
pts = np.array(r['nodes'])
W = np.array(r['weights'])
N = len(pts)
G = collections.defaultdict(list)
for x, y, z in pts:
    G[round(np.hypot(x, y), 12), round(z, 12)].append((x, y, z))
c = np.asarray([len(g) for g in G.values()])
X = np.array([[np.hypot(g[0][0], g[0][1]) / g[0][2], g[0][2]] for g in G.values()])
ph = np.array([round(np.arctan2(g[0][1], g[0][0]) * k / np.pi) * np.pi / k if k > 1 else 0 for g, k in zip(G.values(), c)])
end = time.monotonic() + args.seconds
rng = np.random.default_rng(args.seed)
best = cKDTree(pts).query(pts, k=2)[0][:, 1].min()
for attempt in range(80):
    if time.monotonic() > end:
        break
    P = X.copy()
    if attempt:
        P[:, 1] += rng.normal(0, 0.01, len(P))
        P[c > 1, 0] += rng.normal(0, 0.008, (c > 1).sum())
    X0, e = fit(q, c, ph, rng, min(end, time.monotonic() + 1.5), P)
    if X0 is None or e > 1e-11:
        continue
    pts = np.concatenate([np.c_[a * z * np.cos(theta + 2 * np.pi * np.arange(k) / k), a * z * np.sin(theta + 2 * np.pi * np.arange(k) / k), np.full(k, z)] for (a, z), theta, k in zip(X0, ph, c)])
    ok, mono, margin = verify('cone', q, pts, W)
    sep = cKDTree(pts).query(pts, k=2)[0][:, 1].min()
    R = dict(r, nodes=pts.tolist(), weights=W.tolist())
    if not (ok and mono < 1e-13 and (sep > best) and (margin > 1e-07) and best_symmetric_rule(R)):
        continue
    best = sep
    R.pop('_symkey', None)
    R['method'] = 'Horizontal regular-ring refit with spacing improvement; ' + r['method']
    R['reproduce'] = dict(script='code/cone_equal_ring_polish.py', seed=r['reproduce']['seed'], command=r['reproduce']['command'] + ' && python code/cone_equal_ring_polish.py ' + shlex.join(sys.argv[1:]))
    args.out.mkdir(exist_ok=True, parents=True)
    write_rule(args.out / (R['id'] + '.json'), R)
    print('improved', R['id'], sep, mono, margin, flush=True)
