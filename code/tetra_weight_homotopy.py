#!/usr/bin/env python3
"""Reduce a chiral tetrahedral rule with fixed-weight continuation.

The full invariant Dubiner residual is restored at each continuation stage;
only after the target orbit weight reaches zero is the whole orbit removed.
Rank candidate weights by the projected, scaled Jacobian nullspace. A
bounded-memory analytic Jacobian and its Cholesky Gram factor are reused
for several chord iterations, with fraction-to-boundary backtracking.

This produces proposed rules, not interval proofs. Validate with the stock
MPC checker and submit the new rule for the unchanged rigorous verifier.
"""
import argparse
import sys, json, time, shlex
from pathlib import Path
import numpy as np
from scipy.linalg import blas, cho_factor, cho_solve
from scipy.spatial import cKDTree
import tetra_orbit_chain as tc
import sym_elim as se
from tetra_block_elim import invariant_dimension
from scipy.linalg import qr

class Fast(tc.FastOrbitProblem):

    def res(self, x):
        pts, _ = self.points(x)
        w = x[self.off[-1]:] * self.size
        accum = np.zeros(self.D.M)
        for i in range(0, self.n, 128):
            v = self.D.raw_values(pts[i:i + 128])
            accum += w[i:i + 128] @ v
        return np.concatenate([accum[idx] @ bn for idx, c0, c1, b, bn in self.blocks]) - self.T

    def jac(self, x):
        return super().jac(x, raw_budget=128 << 20)

def blocks(group, basis, seed):
    deg = basis.deg
    rng = np.random.default_rng(seed)
    cum = [int(invariant_dimension(group, n)) for n in range(deg + 1)]
    sizes = np.diff(cum, prepend=0)
    bary = rng.dirichlet(np.full(4, 0.65), int(2 * max(sizes) + 20))
    samples = np.zeros((len(bary), basis.M))
    for perm in group:
        for i in range(0, len(bary), 64):
            samples[i:i + 64] += basis.values(bary[i:i + 64, perm[1:]]) / len(group)
    ds = np.sum(basis.idx, axis=1)
    out = []
    off = 0
    for n, s in enumerate(sizes):
        if s == 0:
            continue
        idx = np.nonzero(ds == n)[0]
        samp = samples[:, idx]
        q, r, _ = qr(samp.T, mode='economic', pivoting=True)
        if abs(r[s - 1, s - 1]) < 1e-10 * abs(r[0, 0]):
            raise ValueError(f'rank fail {n}')
        b = np.ascontiguousarray(q[:, :s])
        err = np.linalg.norm(samp - samp @ b @ b.T) / np.linalg.norm(samp)
        if err > 1e-09:
            raise ValueError(f'incomplete block {n}, {err}')
        bn = np.ascontiguousarray(basis.norm[idx, None] * b)
        out.append((idx, off, off + s, b, bn))
        off += s
    return (out, off)
from rule_io import unpack_rule

def system(p, x):
    J = p.jac(x)
    q = p.off[-1]
    scale = np.r_[np.maximum(np.minimum(x[:q], 1 - x[:q]), 0.0001), np.maximum(x[q:], 1e-10)]
    J *= scale
    H = blas.dsyrk(1, J, lower=1)
    H.flat[::H.shape[0] + 1] += 2e-15 * np.trace(H) / len(H)
    cf = cho_factor(H, lower=True, overwrite_a=True, check_finite=False)
    return (J, cf, scale)

def nullvect(J, cf, k):
    v = -(J.T @ cho_solve(cf, J[:, k], check_finite=False))
    v[k] += 1
    return v

def rank(p, x, J, cf, s):
    q = p.off[-1]
    res = []
    for i0 in range(0, p.n, 64):
        idx = np.arange(i0, min(i0 + 64, p.n))
        B = J[:, q + idx].copy(order='F')
        Z = cho_solve(cf, B, overwrite_b=True, check_finite=False)
        D = -(J.T @ Z)
        D[q + idx, np.arange(len(idx))] += 1
        for k, i in enumerate(idx):
            d = D[:, k]
            freedom = d[q + i]
            if freedom < 1e-08:
                continue
            dx = -x[q + i] / s[q + i] * d / freedom
            trial = x + s * dx
            v = np.maximum(-trial, 0) / s
            v[:q] += np.maximum(trial[:q] - 1, 0) / s[:q]
            score = (np.linalg.norm(dx) + 20 * np.linalg.norm(v)) / p.size[i]
            res.append((float(score), int(i)))
    return sorted(res)

def save(p, x, group, raw, degree, fn, tag):
    pts, w = se.expand(group, p, x)
    minb = se.bary(pts).min()
    sep = cKDTree(pts).query(pts, k=2)[0][:, 1].min()
    cost = np.linalg.norm(p.res(x))
    print('candidate', len(w), cost, minb, w.min(), sep, flush=True)
    if minb <= 0 or w.min() <= 0 or sep < 1e-07 or (cost > 1e-11):
        return
    out = dict(raw)
    out.update(id=f'CA-T3-{degree:02d}-{len(w)}-PI-MPC', points=len(w), origin='found', status='proposed', method=f"A4 homotopy deletion from {raw['id']}, scaled row-space Gauss-Newton correction", author='OpenAI (AI-assisted)', reproduce={'script': 'code/tetra_weight_homotopy.py', 'seed': 67, 'command': shlex.join(['python', 'code/tetra_weight_homotopy.py', *sys.argv[1:]])}, residual_reported=float(cost), nodes=np.column_stack((pts, w)).tolist())
    Path(f"{out['id']}.json").write_text(json.dumps(out, indent=1) + '\n')
    print('SAVED', out['id'], flush=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('degree', type=int)
    ap.add_argument('start', type=Path)
    ap.add_argument('orbit', type=int, nargs='?')
    ap.add_argument('--resume', type=Path)
    ap.add_argument('--step', type=float, default=0.15)
    ap.add_argument('--stop-fraction', type=float, default=0.0)
    args = ap.parse_args()
    degree = args.degree
    fn = args.start
    seed = 67
    t = time.time()
    raw = json.loads(fn.read_text())
    rule = unpack_rule(raw)
    if args.resume and args.orbit is None:
        ap.error('--resume requires the original orbit index')
    if not 0 < args.step <= 0.3:
        ap.error('--step must be in (0, .3]')
    if not 0 <= args.stop_fraction < 1:
        ap.error('--stop-fraction must be in [0,1)')
    group = se.make_group(se.GENS['a4'])
    b = tc.AnalyticTetraBasis(degree)
    bs, n = blocks(group, b, seed)
    print('blocks', n, time.time() - t, flush=True)
    p = Fast(b, bs, n)
    orbits = se.decompose(group, np.asarray(rule['nodes']), np.asarray(rule['weights']))
    x = p.setup(orbits)
    q = p.off[-1]
    print('decomp', len(orbits), len(x), time.time() - t, 'res', np.linalg.norm(p.res(x)), flush=True)
    if args.orbit is None:
        J, cf, s = system(p, x)
        top = rank(p, x, J, cf, s)
        print('top', top[:10], flush=True)
        i = top[0][1]
    else:
        i = args.orbit
        if not 0 <= i < p.n:
            ap.error('orbit index out of range')
    k = q + i
    w0 = x[k]
    frac = 1.0
    if args.resume:
        y = np.load(args.resume)
        if y.shape != x.shape or not np.isfinite(y).all():
            ap.error('invalid checkpoint shape or values')
        x = y
        frac = x[k] / w0
        if not 0 <= frac <= 1 or np.linalg.norm(p.res(x)) > 1e-10:
            ap.error('checkpoint not on expected exact continuation')
    if args.orbit is not None:
        J, cf, s = system(p, x)
    nv = nullvect(J, cf, k)
    print('target orbit', i, p.size[i], w0, nv[k], flush=True)
    lo = np.r_[np.full(q, 1e-12), np.full(p.n, 1e-16)]
    hi = np.r_[np.full(q, 1 - 1e-12), np.full(p.n, 0.166)]
    lo[k] = 0
    ds = args.step
    while frac > args.stop_fraction:
        target = max(args.stop_fraction, frac - ds)
        targetw = target * w0
        y = x.copy()
        r = p.res(y)
        c = np.linalg.norm(r)
        success = False
        stale = 0
        for it in range(35):
            if c < 1e-11 and abs(y[k] - targetw) < w0 * 1e-10:
                success = True
                break
            row = cho_solve(cf, -r, check_finite=False)
            d = J.T @ row
            d += nv * ((targetw - y[k]) / s[k] - d[k]) / nv[k]
            dx = s * d
            merit = np.hypot(c, abs(y[k] - targetw) / w0 * 0.01)
            accepted = False
            for ls in range(15):
                z = y + dx * 2.0 ** (-ls)
                if np.any(z < lo) or np.any(z > hi):
                    continue
                rz = p.res(z)
                cz = np.linalg.norm(rz)
                meritz = np.hypot(cz, abs(z[k] - targetw) / w0 * 0.01)
                if meritz < merit * (1 - 1e-05):
                    y, r, c = (z, rz, cz)
                    accepted = True
                    break
            stale += 1
            print('stage', target, 'iter', it, 'res', c, 'weightfrac', y[k] / w0, 'ls', ls, 'elapsed', time.time() - t, flush=True)
            if c < 1e-11 and abs(y[k] - targetw) < w0 * 1e-10:
                success = True
                break
            if not accepted or ls > 3 or stale >= 5:
                del J, cf
                J, cf, s = system(p, y)
                nv = nullvect(J, cf, k)
                stale = 0
                if nv[k] < 1e-12:
                    break
            if ls > 7 and it > 5:
                break
        if success:
            x = y
            frac = target
            np.save(f'checkpoint-q{degree}.npy', x)
            print('accepted frac', frac, 'res', c, flush=True)
            ds = min(0.3, ds * 1.35)
            if frac == 0:
                o = tc.extract_orbits(p, x)
                o.pop(i)
                x = p.setup(o)
                save(p, x, group, raw, degree, fn, 'homotopy')
                return
        else:
            ds *= 0.5
            print('halve stage', ds, flush=True)
            if ds < 0.005:
                return
            del J, cf
            J, cf, s = system(p, x)
            nv = nullvect(J, cf, k)
if __name__ == '__main__':
    main()
