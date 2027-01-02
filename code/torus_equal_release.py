"""Balanced unrestricted single-node deletion on the torus.

For even target degrees, release an odd-degree antipodal rule into the full
restricted polynomial space: the extra meridian parity blocks represent the
odd moments that were zero by symmetry. A single-node deletion can then
use both angular degrees of freedom rather than whole antipodal pairs.
"""
import argparse, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist
import round_equal_search as s
from scipy.linalg import qr
import build_atlas as a
from rule_io import load_rule, write_rule

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-rule', type=Path, required=True)
    parser.add_argument('--degree', type=int, required=True)
    parser.add_argument('--counts', nargs='+', type=int, required=True)
    parser.add_argument('--seconds', type=int, default=120)
    parser.add_argument('--seed', type=int, default=2026123107)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--deletion-jitter', type=float, default=0.03)
    args = parser.parse_args()
    q = args.degree
    rng = np.random.default_rng(args.seed)
    src = load_rule(args.from_rule)
    X = np.asarray(src['nodes'])
    p = np.c_[np.arctan2(X[:, 1], X[:, 0]), np.arctan2(X[:, 2], np.hypot(X[:, 0], X[:, 1]) - 2)]

    def full_basis(n):
        L = 8 * n + 16
        v = 2 * np.pi * np.arange(L) / L
        rho = 2 + np.cos(v)
        weight = rho / (2 * L)
        blocks = []
        for m in range(n + 1):
            for parity in (0, 1):
                K = (n - m - parity) // 2
                if K < 0:
                    continue
                count = 2 * K + 1
                factor = (rho / 3) ** m * np.sin(v) ** parity
                B = factor[:, None] * np.polynomial.chebyshev.chebvander(np.cos(v), count - 1)
                Q, R = qr(B * np.sqrt(weight[:, None]), mode='economic')
                if np.min(np.abs(np.diag(R))) < 1e-13:
                    raise ValueError('meridian basis lost numerical rank')
                vals = Q / np.sqrt(weight[:, None])
                F = np.fft.rfft(vals, axis=0)[:n + 1] / L
                C = np.vstack([F[0].real, 2 * F[1:].real])
                S = np.vstack([np.zeros(count), -2 * F[1:].imag])
                rhs = vals.T @ weight if m == 0 else np.zeros(count)
                blocks.append((m, C, S, rhs))
        return blocks
    blocks = full_basis(q)
    equations = sum((len(rhs) * (1 if m == 0 else 2) for m, C, S, rhs in blocks)) - 1
    budget = s.interp.memory_budget()
    if budget is not None and 8 * equations * (equations + 2 * len(p)) * 8 > budget:
        parser.error('dense torus system exceeds available workspace')

    def calc(p, j=False):
        z = s.torus_eval(q, p, blocks, j)
        return z[1:]

    def fit(p, deadline):
        damp = 0.0001
        low = np.inf
        best = p.copy()
        for i in range(900):
            if time.monotonic() > deadline:
                break
            r = calc(p)
            err = np.linalg.norm(r)
            if err < low:
                low = err
                best = p.copy()
            if i % 50 == 0:
                print('step', len(p), i, err, flush=True)
            if err < 3e-13:
                break
            J = calc(p, True)
            H = J @ J.T
            H.flat[::len(H) + 1] += damp
            for _ in range(8):
                try:
                    d = J.T @ cho_solve(cho_factor(H, check_finite=False), r, check_finite=False)
                    trial = p - d.reshape(p.shape)
                    new = np.linalg.norm(calc(trial))
                except np.linalg.LinAlgError:
                    new = np.inf
                if new < err:
                    p = trial
                    damp = max(1e-13, damp * 0.3)
                    break
                H.flat[::len(H) + 1] += damp * 4
                damp *= 5
            else:
                break
        return (best, low)

    def thin(p, N):
        F = np.column_stack([calc(x[None, :]) for x in p])
        keep = np.ones(len(p), bool)
        total = F.sum(axis=1)
        norms = (F * F).sum(axis=0)
        while keep.sum() > N:
            score = norms - 2 * (total @ F) + args.deletion_jitter * norms.mean() * rng.random(len(p))
            score[~keep] = np.inf
            k = score.argmin()
            keep[k] = False
            total -= F[:, k]
        return p[keep]
    print('source', src['id'], 'equations', len(calc(p)), 'norm', np.linalg.norm(calc(p)), flush=True)
    stop = time.monotonic() + args.seconds
    for N in args.counts:
        if time.monotonic() > stop:
            break
        if N >= len(p):
            continue
        cand, low = fit(thin(p, N), min(stop, time.monotonic() + 40))
        xp, _ = s.coordinates('torus', cand)
        nodes = xp
        w = np.full(N, a.VOL['torus'] / N)
        raw = a.moment_residual('torus', q, nodes, w)
        sep = pdist(nodes).min()
        print('result', N, low, raw, sep, flush=True)
        if low > 1e-09 or raw > a.RES_TOL * 0.2 or sep < 1e-05:
            continue
        p = cand
        rid = f'CA-Q3-{q:02d}-{N}-PI-EQW'
        oldcmd = src['reproduce']['command']
        cmd = f"{oldcmd} && python code/torus_equal_release.py --from-rule results/{src['id']}.json --degree {q} --counts {' '.join(map(str, args.counts))} --seconds {args.seconds} --seed {args.seed} --deletion-jitter {args.deletion_jitter} --out results"
        rec = dict(id=rid, domain='torus', family='equal_weights', dimension=3, degree=q, points=N, quality='PI', origin='found', status='proposed', author='OpenAI Codex (AI-assisted)', method=f"Balanced warm symmetry-release node deletion from {src['id']} in stable Fourier orthogonal moments, damped minimum norm Newton; {src['method']}", reproduce=dict(script='code/torus_equal_release.py', seed=src['reproduce']['seed'], command=cmd), nodes=nodes.tolist(), weights=w.tolist())
        args.out.mkdir(exist_ok=True, parents=True)
        write_rule(args.out / (rid + '.json'), rec)
if __name__ == '__main__':
    main()
