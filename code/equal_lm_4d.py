"""Equal-weight cubature on [-1,1]^4 and the unit pentatope.

Levenberg-Marquardt on an orthonormal polynomial basis, restricted to the invariant
polynomials of a small symmetry group, with multistart and node-orbit removal.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from four_d_basis import simplex_dubiner_scale, invariant_basis, fixed_workspace_bytes
from search_memory import workspace_budget_bytes

ROOT = Path(__file__).resolve().parents[1]


def group_matrices(dom, name):
    """Return the group as a list of affine maps (A, b)."""
    if dom == 'tesseract':
        gens = {'none': [],
                'central': [-np.eye(4)],
                'c3': [np.eye(4)[[1, 2, 0, 3]]],
                'z4': [np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], float)],
                'z8': [np.array([[0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], float)],
                'q8': [np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], float),
                       np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]], float)]}[name]
        gens = [(g, np.zeros(4)) for g in gens]
    else:
        # Permutations of the five barycentric coordinates.
        perms = {'none': [], 'c2': [[1, 0, 3, 2, 4]], 'c3': [[1, 2, 0, 3, 4]], 'c5': [[1, 2, 3, 4, 0]],
                 'd5': [[1, 2, 3, 4, 0], [0, 4, 3, 2, 1]]}[name]
        full = np.vstack((np.eye(4), -np.ones(4)))
        shift = np.array([0, 0, 0, 0, 1.])
        gens = [(full[p][:4], shift[p][:4]) for p in perms]
    group = [(np.eye(4), np.zeros(4))]
    i = 0
    while i < len(group):
        a, b = group[i]
        for c, d in gens:
            e = (c @ a, c @ b + d)
            if not any(np.allclose(e[0], f[0]) and np.allclose(e[1], f[1]) for f in group):
                group.append(e)
        i += 1
    return group


class Model:
    def __init__(self, dom, q, name):
        self.dom = dom
        self.q = q
        self.group = group_matrices(dom, name)
        self.exps = np.array([a for a in itertools.product(range(q + 1), repeat=4) if sum(a) <= q])
        k = len(self.exps)
        self.scale = (np.ones(k) if dom == 'tesseract'
                      else simplex_dubiner_scale(self.exps))
        rng = np.random.default_rng(1)
        self.basis = invariant_basis(
            self.exps, self.group, dom == 'pentatope',
            lambda points: self.raw(points)[0] * self.scale, rng)
        self.full = self.scale[:, None] * self.basis
        fixed = np.zeros(4) if dom == 'tesseract' else np.full(4, 0.2)
        self.fixed = fixed
        self.fixed_value = (self.raw(fixed[None])[0] @ self.full)[0]

    @property
    def ortho(self):
        """Keep the original diagonal-matrix API for older refit scripts."""
        return np.diag(self.scale)

    def quadrature(self, n):
        """Conical product Gauss rule on the pentatope."""
        from scipy.special import roots_jacobi
        rules = []
        for d in range(4):
            t, w = roots_jacobi(n, 3 - d, 0)
            rules.append(((t + 1) / 2, w / 2 ** (4 - d)))
        x = []
        w = []
        for idx in itertools.product(range(n), repeat=4):
            rest = 1.0
            p = []
            weight = 1.0
            for d, i in enumerate(idx):
                p.append(rest * rules[d][0][i])
                rest *= 1 - rules[d][0][i]
                weight *= rules[d][1][i]
            x.append(p)
            w.append(weight)
        return np.array(x), np.array(w)

    def raw(self, x, grad=False):
        """Basis values (points by functions) and gradients."""
        if self.dom == 'pentatope':
            return self.dubiner(x, grad)
        t = x
        q = self.q
        p = np.empty((q + 1, len(x), 4))
        d = np.zeros((q + 1, len(x), 4))
        p[0] = 1
        p[1] = t
        d[1] = 1
        for n in range(1, q):
            p[n + 1] = ((2 * n + 1) * t * p[n] - n * p[n - 1]) / (n + 1)
            d[n + 1] = d[n - 1] + (2 * n + 1) * p[n]
        norm = np.sqrt(2 * np.arange(q + 1) + 1)
        p *= norm[:, None, None]
        d *= norm[:, None, None]
        v = [p[self.exps[:, c], :, c] for c in range(4)]
        a = v[0] * v[1]
        b = v[2] * v[3]
        value = (a * b).T
        if not grad:
            return value, None
        scale = 1
        g = [d[self.exps[:, c], :, c] * scale for c in range(4)]
        jac = np.stack((g[0] * v[1] * b, v[0] * g[1] * b, a * g[2] * v[3], a * v[2] * g[3]), axis=2)
        return value, jac.transpose(1, 0, 2)

    def dubiner(self, x, grad=False):
        """Orthogonal (not normalized) simplex polynomials from homogenized Jacobi recurrences."""
        q = self.q
        m = len(x)
        value = np.ones((len(self.exps), m))
        deriv = np.zeros((len(self.exps), m, 4)) if grad else None
        rest = np.ones(m)
        drest = np.zeros((m, 4))
        for k in range(4):
            unit = np.zeros(4)
            unit[k] = 1
            u = 2 * x[:, k] - rest
            du = 2 * unit - drest
            tail = self.exps[:, k + 1:].sum(axis=1)
            for t in np.unique(tail):
                a = 2 * t + 3 - k
                h = [np.ones(m)]
                d = [np.zeros((m, 4))]
                h.append(((a + 2) * u + a * rest) / 2)
                d.append(((a + 2) * du + a * drest) / 2)
                for n in range(1, q):
                    c0 = 2 * (n + 1) * (n + a + 1) * (2 * n + a)
                    c1 = (2 * n + a + 1) * (2 * n + a + 2) * (2 * n + a) / c0
                    c2 = (2 * n + a + 1) * a * a / c0
                    c3 = 2 * (n + a) * n * (2 * n + a + 2) / c0
                    lin = c1 * u + c2 * rest
                    h.append(lin * h[n] - c3 * rest * rest * h[n - 1])
                    d.append((c1 * du + c2 * drest) * h[n][:, None] + lin[:, None] * d[n]
                             - c3 * (2 * rest[:, None] * drest * h[n - 1][:, None] + (rest * rest)[:, None] * d[n - 1]))
                rows = np.flatnonzero(tail == t)
                h = np.array(h)[self.exps[rows, k]]
                if grad:
                    d = np.array(d)[self.exps[rows, k]]
                    deriv[rows] = deriv[rows] * h[:, :, None] + value[rows][:, :, None] * d
                value[rows] *= h
            rest = rest - x[:, k]
            drest = drest - unit
        return value.T, deriv.transpose(1, 0, 2) if grad else None

    def random_points(self, rng, n):
        if self.dom == 'tesseract':
            return rng.uniform(-1, 1, (n, 4))
        return rng.dirichlet(np.ones(5), n)[:, :4]

    def random_parameters(self, rng, n):
        if self.dom == 'tesseract':
            return np.arcsin(rng.uniform(-0.98, 0.98, (n, 4)))
        return np.sqrt(rng.dirichlet(np.ones(5) * 0.9, n))

    def decode(self, u):
        if self.dom == 'tesseract':
            return np.sin(u)
        s = u * u
        return s[:, :4] / s.sum(axis=1)[:, None]

    def residual(self, u, total, nfix, jac=False):
        x = self.decode(u)
        value, grad = self.raw(x, jac)
        order = len(self.group)
        f = (order * value.sum(axis=0) @ self.full + nfix * self.fixed_value) / total
        if not jac:
            return f
        m = len(u)
        g = np.tensordot(self.full.T, grad, axes=(1, 1)) * (order / total)
        if self.dom == 'tesseract':
            g = g * np.cos(u)[None]
        else:
            s = (u * u).sum(axis=1)
            dx = (np.eye(4, 5)[None] - x[:, :, None]) * (2 * u / s[:, None])[:, None, :]
            g = np.einsum('rmc,mcp->rmp', g, dx)
        return f, g.reshape(len(f), -1)


def solve(model, u, total, nfix, maxit=300, patience=40):
    """Levenberg-Marquardt; returns parameters and largest residual."""
    f, j = model.residual(u, total, nfix, True)
    cost = f @ f
    lam = 1e-2
    history = [cost]
    for it in range(maxit):
        if np.abs(f).max() < 2e-14:
            break
        if j.shape[0] <= j.shape[1]:
            a = j @ j.T
        else:
            a = j.T @ j
        while True:
            b = a + lam * np.eye(len(a))
            if j.shape[0] <= j.shape[1]:
                step = -j.T @ np.linalg.solve(b, f)
            else:
                step = -np.linalg.solve(b, j.T @ f)
            v = u + step.reshape(u.shape)
            g = model.residual(v, total, nfix)
            if g @ g < cost:
                u = v
                lam = max(lam / 4, 1e-13)
                break
            lam *= 6
            if lam > 1e8:
                return u, np.abs(f).max()
        f, j = model.residual(u, total, nfix, True)
        cost = f @ f
        history.append(cost)
        # Abort stagnating runs early.
        if len(history) > patience and cost > 0.5 * history[-patience] and cost > 1e-20:
            break
    return u, np.abs(f).max()


def weighted(model, u, v, total, nfix, mu, jac):
    """Moment residual with free weights (1 + v) / total and a penalty mu * v."""
    x = model.decode(u)
    value, grad = model.raw(x, jac)
    order = len(model.group)
    c = value @ model.full
    w = order * (1 + v) / total
    f = np.r_[w @ c + nfix / total * model.fixed_value, mu * v]
    if not jac:
        return f
    g = np.tensordot(model.full.T, grad, axes=(1, 1)) * w[None, :, None]
    if model.dom == 'tesseract':
        g = g * np.cos(u)[None]
    else:
        s = (u * u).sum(axis=1)
        dx = (np.eye(4, 5)[None] - x[:, :, None]) * (2 * u / s[:, None])[:, None, :]
        g = np.einsum('rmc,mcp->rmp', g, dx)
    m = len(u)
    top = np.hstack((g.reshape(len(g), -1), c.T * order / total))
    bottom = np.hstack((np.zeros((m, u.size)), mu * np.eye(m)))
    return f, np.vstack((top, bottom))


def homotopy(model, u, total, nfix):
    """Start with free weights and pull them to the equal value."""
    v = np.zeros(len(u))
    size = u.size
    for mu in (1e-3, 4e-3, 1.5e-2, 5e-2, 0.15, 0.5, 2.0):
        lam = 1e-3
        f, j = weighted(model, u, v, total, nfix, mu, True)
        for it in range(50):
            a = j.T @ j
            while True:
                step = -np.linalg.solve(a + lam * np.eye(len(a)), j.T @ f)
                nu = u + step[:size].reshape(u.shape)
                nv = v + step[size:]
                g = weighted(model, nu, nv, total, nfix, mu, False)
                if g @ g < f @ f and nv.min() > -0.99:
                    break
                lam *= 6
                if lam > 1e8:
                    break
            if lam > 1e8:
                break
            gain = (g @ g) / (f @ f)
            u, v = nu, nv
            lam = max(lam / 4, 1e-12)
            if gain > 0.98:
                break
            f, j = weighted(model, u, v, total, nfix, mu, True)
    return u


def min_distance(model, u, nfix):
    y = model.decode(u)
    x = np.vstack([y @ a.T + b for a, b in model.group] + [np.tile(model.fixed, (nfix, 1))])
    d = ((x[:, None] - x[None]) ** 2).sum(axis=2) + 10 * np.eye(len(x))
    return np.sqrt(d.min()), x


def write(model, u, total, nfix, args, name, out, first_step):
    sys.path.insert(0, str(Path(args.repo) / 'tools'))
    from rule_io import dumps_rule, with_symmetry
    x = min_distance(model, u, nfix)[1]
    volume = 16.0 if model.dom == 'tesseract' else 1.0 / 24.0
    short = 'C4' if model.dom == 'tesseract' else 'T4'
    ident = f'CA-{short}-{model.q:02d}-{total}-PI-EQW'
    how = 'no symmetry' if name == 'none' else f'orbits of the group {name} (invariant equations only)'
    rule = dict(id=ident, domain=model.dom, family='equal_weights', dimension=4, degree=model.q, points=total,
                quality='PI', origin='found', status='proposed', symmetry='none',
                method=f'Equal weights, {how}; Levenberg-Marquardt on an orthonormal polynomial basis, '
                       'multistart and removal of node orbits.',
                reproduce=dict(script='code/equal_lm_4d.py', seed=args.seed,
                               command=f'python code/equal_lm_4d.py {model.dom} {model.q} --group {name} '
                                       f'--start {args.start} --seed {args.seed} --stop {total} --tries {args.tries} --step {first_step} '
                                       f'--maxit {args.maxit} --patience {args.patience}{" --homotopy" if args.homotopy else ""} --out results'),
                nodes=x.tolist(), weights=[volume / total] * total)
    rule = with_symmetry(rule)
    out.mkdir(parents=True, exist_ok=True)
    (out / (ident + '.json')).write_text(dumps_rule(rule), encoding='utf8')
    return ident


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('domain', choices=['tesseract', 'pentatope'])
    p.add_argument('degree', type=int)
    p.add_argument('--group', default='none')
    p.add_argument('--start', type=int, required=True, help='initial node count')
    p.add_argument('--stop', type=int, default=0, help='stop when this node count is reached')
    p.add_argument('--tries', type=int, default=40, help='attempts per node count before giving up')
    p.add_argument('--homotopy', action='store_true', help='free-weight continuation before every other attempt')
    p.add_argument('--maxit', type=int, default=300)
    p.add_argument('--patience', type=int, default=40)
    p.add_argument('--step', type=int, default=1, help='node decrement until the first failure')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--seconds', type=float, default=600)
    p.add_argument('--repo', default='.')
    p.add_argument('--out', type=Path, default=Path('results'))
    args = p.parse_args()
    args.step_back = 1
    first_step = args.step
    started = time.monotonic()
    maps = group_matrices(args.domain, args.group)
    exps = np.array([a for a in itertools.product(range(args.degree + 1), repeat=4)
                     if sum(a) <= args.degree])
    reps = (args.start + len(maps) - 1) // len(maps)
    if fixed_workspace_bytes(exps, maps, args.domain == "pentatope", reps) > workspace_budget_bytes():
        print("4D fixed-weight system exceeds available workspace.", flush=True)
        return
    try:
        model = Model(args.domain, args.degree, args.group)
    except MemoryError as exc:
        print(exc, flush=True)
        return
    order = len(model.group)
    rng = np.random.default_rng(args.seed)
    neq = model.basis.shape[1]
    print('equations', neq, 'group order', order, 'count bound', int(np.ceil(neq / 4)) * order, flush=True)
    total = args.start
    best_u = None
    while total > 0 and time.monotonic() - started < args.seconds:
        m, nfix = divmod(total, order)
        # Only one node may sit at the fixed point of the group.
        if nfix > 1:
            total -= 1
            continue
        if 4 * m < neq - 2:
            print('below count bound', total, flush=True)
            break
        found = None
        for trial in range(args.tries):
            if time.monotonic() - started > args.seconds:
                break
            if best_u is not None and len(best_u) >= m and trial % 4 != 3:
                drop = len(best_u) - m
                u = np.delete(best_u, rng.choice(len(best_u), drop, replace=False), axis=0) if drop else best_u.copy()
                u = u + rng.normal(0, [0.0, 0.03, 0.15][trial % 4 % 3], u.shape)
            else:
                u = model.random_parameters(rng, m)
            if args.homotopy and trial % 2 == 0:
                u = homotopy(model, u, total, nfix)
            u, err = solve(model, u, total, nfix, args.maxit, args.patience)
            if err < 3e-13 and min_distance(model, u, nfix)[0] > 1e-4:
                found = u
                break
        if found is None:
            print('no solution', total, f'{time.monotonic() - started:.0f}s', flush=True)
            if best_u is not None and args.step > 1:
                total = len(best_u) * order + 1 - args.step_back
                args.step = 1
                continue
            if best_u is not None:
                # Skip one level once; two failures in a row end the search.
                if not getattr(args, 'failed', False):
                    args.failed = True
                    total -= 1
                    continue
                break
            total += max(1, order, total // 12)
            continue
        args.failed = False
        best_u = found
        ident = write(model, best_u, total, nfix, args, args.group, args.out, first_step)
        print('FOUND', ident, 'trial', trial, f'{time.monotonic() - started:.0f}s', flush=True)
        if total <= args.stop:
            break
        total -= max(args.step, order if order > 2 else 1)
    print('done', flush=True)


if __name__ == '__main__':
    main()
