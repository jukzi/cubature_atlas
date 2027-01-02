"""Equal-weight cubature on [-1,1]^4 and the unit pentatope: cold starts and node reduction.

A node (orbit) is removed by continuation: its weight is scaled from the common value down to
zero while Levenberg-Marquardt keeps the moment equations solved; the others keep equal weights.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from equal_lm_4d import Model, min_distance


class Fast:
    """Weighted residual and Jacobian of the invariant moment equations."""

    def __init__(self, dom, q, group):
        self.m = Model(dom, q, group)
        self.order = len(self.m.group)
        full = self.m.full
        self.idx = None
        if dom == 'tesseract' and group in ('none', 'central'):
            # The invariant basis is just a subset of the Legendre products.
            self.idx = np.flatnonzero(np.abs(full).max(axis=1) > 1e-10)
            self.m.exps = self.m.exps[self.idx]
            # The fixed central node must use the same ordering as the reduced basis.
            self.m.fixed_value = self.m.raw(self.m.fixed[None])[0][0]
            self.neq = len(self.idx)
        else:
            self.neq = full.shape[1]

    def __call__(self, u, w, const, jac=False):
        """u: orbit representatives, w: orbit node weights (fractions of the volume)."""
        m = self.m
        x = m.decode(u)
        value, grad = m.raw(x, jac)
        if self.idx is None:
            value = value @ m.full
        f = self.order * (w @ value) + const
        if not jac:
            return f
        if self.idx is None:
            g = np.tensordot(m.full.T, grad, axes=(1, 1))
        else:
            g = grad.transpose(1, 0, 2)
        g = g * (self.order * w)[None, :, None]
        if m.dom == 'tesseract':
            g = g * np.cos(u)[None]
        else:
            s = (u * u).sum(axis=1)
            dx = (np.eye(4, 5)[None] - x[:, :, None]) * (2 * u / s[:, None])[:, None, :]
            g = np.einsum('rmc,mcp->rmp', g, dx)
        return f, g.reshape(len(f), -1)


def lm(model, u, w, const, maxit, patience=30, lam=1e-3, tol=2e-14):
    f, j = model(u, w, const, True)
    cost = f @ f
    hist = [cost]
    for it in range(maxit):
        if np.abs(f).max() < tol:
            break
        wide = j.shape[0] <= j.shape[1]
        a = j @ j.T if wide else j.T @ j
        rhs = f if wide else j.T @ f
        while True:
            b = a.copy()
            b[np.diag_indices_from(b)] += lam
            try:
                s = cho_solve(cho_factor(b, check_finite=False), rhs, check_finite=False)
                v = u - (j.T @ s if wide else s).reshape(u.shape)
                g = model(v, w, const)
                ok = g @ g < cost
            except np.linalg.LinAlgError:
                ok = False
            if ok:
                u = v
                lam = max(lam / 5, 1e-12)
                break
            lam *= 8
            if lam > 1e7:
                return u, np.abs(f).max()
        f, j = model(u, w, const, True)
        cost = f @ f
        hist.append(cost)
        if len(hist) > patience and cost > 0.5 * hist[-patience] and cost > 1e-22:
            break
    return u, np.abs(f).max()


def weights(model, n, nfix, j=None, t=1.0):
    """Node weights when orbit j carries the fraction t of the common weight."""
    total = model.order * (n - (0 if j is None else 1 - t)) + nfix
    w = np.full(n, 1 / total)
    if j is not None:
        w[j] *= t
    return w, nfix / total * model.m.fixed_value


def ramp(model, u, nfix, j, deadline):
    """Scale the weight of orbit j to zero; return the reduced solution or None."""
    t, dt = 1.0, 0.25
    prev = None
    n = len(u)
    while t > 0:
        if time.monotonic() > deadline:
            return None
        nt = max(t - dt, 0.0)
        w, const = weights(model, n, nfix, j, nt)
        start = u
        if prev is not None:
            start = u + (u - prev[0]) * min((t - nt) / (prev[1] - t), 1.5)
        v, err = lm(model, start, w, const, 12, patience=6, lam=1e-6, tol=1e-11)
        if err < 1e-9:
            prev = (u, t)
            u, t = v, nt
            dt *= 1.7
        else:
            dt /= 3
            prev = None
            if dt < 0.004:
                # Last resort: jump to zero weight with a long solve.
                break
    v = np.delete(u, j, axis=0)
    w, const = weights(model, n - 1, nfix)
    v, err = lm(model, v, w, const, 120 if t > 0 else 30, patience=25)
    return v if err < 3e-13 else None


def cold(model, rng, n, nfix, maxit):
    u = model.m.random_parameters(rng, n)
    w, const = weights(model, n, nfix)
    u, err = lm(model, u, w, const, maxit, patience=40, lam=1e-2)
    return u if err < 3e-13 else None


def hop(model, rng, u, nfix, deadline, args):
    """Monotonic basin hopping at one orbit less: relocate a few orbits and keep improvements."""
    n = len(u) - 1
    w, const = weights(model, n, nfix)
    best, cost = None, np.inf
    while time.monotonic() < deadline:
        if best is None:
            v = np.delete(u, rng.integers(n + 1), axis=0)
        else:
            v = best.copy()
            k = rng.integers(1, 6)
            rows = rng.choice(n, k, replace=False)
            if rng.random() < 0.6:
                v[rows] = model.m.random_parameters(rng, k)
            else:
                v[rows] += rng.normal(0, 0.3, (k, v.shape[1]))
        v, err = lm(model, v, w, const, args.hopit, patience=25, lam=1e-3)
        f = model(v, w, const)
        if err < 1e-8:
            v, err = lm(model, v, w, const, 300, patience=40, lam=1e-6)
            if err < 3e-13 and min_distance(model.m, v, nfix)[0] > 1e-3:
                return v
        if f @ f < cost:
            best, cost = v, f @ f
    return None


def orbit_reps(model, nodes):
    """Split a node list into orbit representatives and the number of nodes at the fixed point."""
    left = list(range(len(nodes)))
    reps, nfix = [], 0
    while left:
        x = nodes[left[0]]
        if model.order > 1 and np.abs(x - model.m.fixed).max() < 1e-9:
            nfix += 1
            left.pop(0)
            continue
        reps.append(x)
        for a, b in model.m.group:
            d = [np.abs(nodes[i] - a @ x - b).max() for i in left]
            k = int(np.argmin(d))
            if d[k] > 1e-8:
                raise ValueError('rule is not invariant under the group')
            left.pop(k)
    return np.array(reps), nfix


def encode(model, x):
    if model.m.dom == 'tesseract':
        return np.arcsin(np.clip(x, -1, 1))
    bary = np.column_stack((x, 1 - x.sum(axis=1)))
    return np.sqrt(np.clip(bary, 0, 1))


def save(model, u, nfix, args, source):
    sys.path.insert(0, str(Path(args.repo) / 'tools'))
    from rule_io import dumps_rule, with_symmetry
    m = model.m
    x = min_distance(m, u, nfix)[1]
    total = len(x)
    if min_distance(m, u, nfix)[0] < 1e-4 or (m.dom == 'pentatope' and min(x.min(), (1 - x.sum(axis=1)).min()) < -1e-14):
        return None
    volume = 16.0 if m.dom == 'tesseract' else 1.0 / 24.0
    short = 'C4' if m.dom == 'tesseract' else 'T4'
    ident = f'CA-{short}-{m.q:02d}-{total}-PI-EQW'
    how = 'no symmetry' if args.group == 'none' else f'orbits of the group {args.group} (invariant equations only)'
    command = (f'python code/equal_reduce_4d.py {m.dom} {m.q} --group {args.group} --seed {args.seed} '
               f'--stop {total} --seconds {args.seconds:g} --candidates {args.candidates} --hop {args.hop:g} --hopit {args.hopit} --out results')
    command += f' --rule {source}' if source else f' --start {args.start}'
    rule = dict(id=ident, domain=m.dom, family='equal_weights', dimension=4, degree=m.q, points=total,
                quality='PI', origin='found', status='proposed', symmetry='none',
                method=f'Equal weights, {how}; Levenberg-Marquardt on an orthonormal polynomial basis from random '
                       'starts, then node removal by continuation in the weight of the removed node.',
                reproduce=dict(script='code/equal_reduce_4d.py', seed=args.seed, command=command),
                nodes=x.tolist(), weights=[volume / total] * total)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / (ident + '.json')).write_text(dumps_rule(with_symmetry(rule)), encoding='utf8')
    return ident


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('domain', choices=['tesseract', 'pentatope'])
    p.add_argument('degree', type=int)
    p.add_argument('--group', default='none')
    p.add_argument('--start', type=int, default=0, help='node count of the random start')
    p.add_argument('--rule', default='', help='start from this equal-weight rule file instead')
    p.add_argument('--stop', type=int, default=0)
    p.add_argument('--candidates', type=int, default=30, help='orbits tried for removal by continuation')
    p.add_argument('--hop', type=float, default=0, help='seconds of basin hopping when continuation fails')
    p.add_argument('--hopit', type=int, default=80, help='iterations per basin-hopping step')
    p.add_argument('--maxit', type=int, default=600)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--seconds', type=float, default=600)
    p.add_argument('--repo', default='.')
    p.add_argument('--out', type=Path, default=Path('results'))
    args = p.parse_args()
    started = time.monotonic()
    deadline = started + args.seconds
    model = Fast(args.domain, args.degree, args.group)
    rng = np.random.default_rng(args.seed)
    print('equations', model.neq, 'group order', model.order, 'count bound', int(np.ceil(model.neq / 4)) * model.order, flush=True)
    if args.rule:
        data = json.loads(Path(args.rule).read_text(encoding='utf8'))
        u, nfix = orbit_reps(model, np.array(data['nodes'])[:, :4])
        u = encode(model, u)
        w, const = weights(model, len(u), nfix)
        u, err = lm(model, u, w, const, 100)
        print('start', len(u), nfix, 'residual', err, flush=True)
        if err > 3e-13:
            return
    else:
        nfix = args.start % model.order if model.order > 1 else 0
        total = args.start
        u = None
        while u is None and time.monotonic() < deadline:
            if total % model.order > 1:
                total -= total % model.order
            nfix = total % model.order
            u = cold(model, rng, total // model.order, nfix, args.maxit)
            if u is not None and min_distance(model.m, u, nfix)[0] < 1e-3:
                u = None
            print('cold', total, 'ok' if u is not None else 'fail', f'{time.monotonic() - started:.0f}s', flush=True)
            if u is None:
                total += max(model.order, total // 10)
        if u is None:
            return
        print('saved', save(model, u, nfix, args, ''), flush=True)
    while time.monotonic() < deadline and len(u) * model.order + nfix > args.stop:
        n = len(u)
        if 4 * (n - 1) < model.neq:
            break
        # Candidates: first nodes that nearly coincide with another node or orbit, then random ones.
        y = model.m.decode(u)
        allx = np.vstack([y @ a.T + b for a, b in model.m.group])
        d = ((y[:, None] - allx[None]) ** 2).sum(axis=2)
        d[np.arange(n), np.arange(n)] = 100
        near = np.argsort(d.min(axis=1))
        order = list(dict.fromkeys(list(near[:2]) + list(rng.permutation(n))))
        found = None
        for trial, j in enumerate(order[:args.candidates]):
            found = ramp(model, u, nfix, j, min(deadline, time.monotonic() + args.seconds / 3))
            if found is not None and min_distance(model.m, found, nfix)[0] < 1e-3:
                found = None
            if found is not None or time.monotonic() > deadline:
                break
        if found is None and args.hop:
            found = hop(model, rng, u, nfix, min(deadline, time.monotonic() + args.hop), args)
            trial = -1
        if found is None:
            break
        u = found
        total = len(u) * model.order + nfix
        ident = save(model, u, nfix, args, args.rule)
        print('saved', ident, 'trial', trial, f'{time.monotonic() - started:.0f}s', flush=True)
    print('done', len(u) * model.order + nfix, f'{time.monotonic() - started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
