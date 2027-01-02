"""Equal-weight cone rules with regular horizontal polygon rings and D2 reflections."""
import argparse, math, shlex, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from cone_sym_continue import Basis
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule, rule_symmetry_key
from rule_io import write_rule

def fit(q, counts, phases, rng, deadline, start=None):
    counts = np.asarray(counts)
    phases = np.asarray(phases)
    nr = len(counts)
    ring = counts > 1
    idx = np.flatnonzero(ring)
    K = counts.sum()
    B = Basis(q, 2)
    m = B.modes[:, 0]
    fac = m[:, None] % counts[None, :] == 0
    fac[:, ~ring] &= m[:, None] == 0
    active = fac.any(axis=1) & (np.arange(len(m)) != 0)
    M = counts / K
    if len(idx) + nr < active.sum():
        return (None, np.inf)
    if start is None:
        z = np.cbrt((np.cumsum(counts) - rng.uniform(0.2, 0.8, nr) * counts) / K)
        z = z[rng.permutation(nr)]
        a = np.sqrt(rng.uniform(0.015, 0.99, len(idx)))
        p = np.r_[a, z]
    else:
        p = np.r_[start[idx, 0], start[:, 1]]

    def ev(p, jac=False):
        if time.monotonic() > deadline:
            raise TimeoutError
        a = np.zeros(nr)
        a[idx] = p[:len(idx)]
        z = p[len(idx):]
        V, R, Z, T = B(a * z, z, phases, jac)
        if jac:
            return np.hstack(((R * z * fac * M)[:, idx], (Z + R * a) * fac * M))[active]
        return (V * fac @ M)[active]
    try:
        sol = least_squares(ev, p.clip(1e-05, 1 - 1e-05), jac=lambda p: ev(p, True), bounds=(1e-05, 1 - 1e-05), ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=220, x_scale='jac')
    except TimeoutError:
        return (None, np.inf)
    e = float(np.max(np.abs(sol.fun)))
    a = np.zeros(nr)
    a[idx] = sol.x[:len(idx)]
    z = sol.x[len(idx):]
    return (np.c_[a, z], e)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degrees', nargs='+', type=int, required=True)
    p.add_argument('--seed', type=int, default=2701)
    p.add_argument('--seconds', type=int, default=170)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(args.seed)
    stop = time.monotonic() + args.seconds
    for iq, q in enumerate(args.degrees):
        end = time.monotonic() + (stop - time.monotonic()) / (len(args.degrees) - iq)
        mfull = 2 * (q // 2 + 1)
        best = None
        best_n = 10 ** 9
        low = np.inf
        fullE = sum((q - 2 * j + 1 for j in range(q // 2 + 1))) - 1
        e = 3
        attempts = 0
        while time.monotonic() < end:
            attempts += 1
            if best is not None and attempts % 3 != 0:
                X, ct, ph = best
                ct = ct.copy()
                ph = ph.copy()
                X = X.copy()
                k = rng.choice(len(ct))
                if ct[k] > 2 and rng.random() < 0.45:
                    ct[k] -= 2
                    ph[k] = rng.integers(2) * np.pi / ct[k]
                else:
                    ct = np.delete(ct, k)
                    ph = np.delete(ph, k)
                    X = np.delete(X, k, axis=0)
                if len(ct) < 3:
                    continue
            else:
                rings = max(3, math.ceil(fullE / 2)) + rng.integers(1, 5)
                axis = rng.integers(max(1, q // 3), q + 3)
                if attempts % 3 == 1:
                    ct = np.r_[np.full(rings, mfull), np.ones(axis, dtype=int)]
                else:
                    ct = np.r_[rng.choice(np.arange(2, mfull + 1, 2), rings + q // 2, p=np.arange(1, mfull // 2 + 1) / sum(np.arange(1, mfull // 2 + 1))), np.ones(axis, dtype=int)]
                if ct.sum() >= best_n:
                    continue
                ph = np.where(ct > 1, rng.integers(0, 2, len(ct)) * np.pi / ct, 0.0)
                X = None
            X, e = fit(q, ct, ph, rng, min(end, time.monotonic() + 0.8), X)
            if np.isfinite(e):
                low = min(low, e)
            if X is None or e > 1e-11:
                continue
            N = int(ct.sum())
            if N >= best_n:
                continue
            pts = np.concatenate([np.c_[a * z * np.cos(theta + 2 * np.pi * np.arange(k) / k), a * z * np.sin(theta + 2 * np.pi * np.arange(k) / k), np.full(k, z)] for (a, z), theta, k in zip(X, ph, ct)])
            W = np.full(N, math.pi / (3 * N))
            ok, mono, margin = verify('cone', q, pts, W)
            sep = cKDTree(pts).query(pts, k=2)[0][:, 1].min()
            rid = f'CA-K3-{q:02d}-{N}-PI-EQW'
            r = dict(id=rid, domain='cone', family='equal_weights', dimension=3, degree=q, points=N, quality='PI', origin='found', status='proposed', author='ChatGPT (AI-assisted)', method=f'Equal-mass D2 horizontal regular polygon rings, sizes {ct.tolist()}, collapsed Zernike-Jacobi orthonormal moments with exact Fourier cancellation. Axis singletons; independent radius and height, ring deletion/order demotion and refitting.', reproduce=dict(script='code/cone_equal_rings.py', seed=args.seed, command='python code/cone_equal_rings.py ' + shlex.join(sys.argv[1:])), nodes=pts.tolist(), weights=W.tolist())
            if not (ok and mono < 1e-13 and (sep > 1e-05) and (margin > 1e-07) and best_symmetric_rule(r)):
                continue
            best = (X, ct, ph)
            best_n = N
            print('ACCEPT', rid, e, mono, margin, sep, rule_symmetry_key(r), ct.tolist(), flush=True)
            r.pop('_symkey', None)
            write_rule(args.out / (rid + '.json'), r)
        print('degree', q, 'attempts', attempts, 'best count', best_n, 'lowest norm', low, flush=True)
if __name__ == '__main__':
    main()
