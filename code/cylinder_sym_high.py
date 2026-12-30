"""Stable orthogonal cylinder invariant solve with random stratified orbit structures."""
import argparse, itertools, json, math, sys, time, shlex
from pathlib import Path
import numpy as np
from scipy.special import eval_jacobi, eval_legendre
import rotsolve as r
from round_volume_warm import verify
from rule_io import dumps_rule

class Basis:

    def __init__(self, n, k):
        self.n = n
        self.rows = [(m, j, c) for m in range(0, n + 1, k) for j in range((n - m) // 2 + 1) for c in range(0, n - m - 2 * j + 1, 2)]
        self.E = len(self.rows)
        self.m, self.j, self.c = [np.array([a[i] for a in self.rows])[:, None] for i in range(3)]
        self.norm = np.sqrt((2 * self.j + self.m + 1) * (2 * self.c + 1) * np.where(self.m > 0, 2, 1))

    def __call__(self, R, Z, T, der):
        m, j, c = (self.m, self.j, self.c)
        P = eval_jacobi(j, 0, m, 2 * R * R - 1)
        L = eval_legendre(c, Z)
        a = np.cos(m * T)
        powr = R ** m
        out = self.norm * powr * P * L
        V = out * a
        if not der:
            return (V, None, None, None)
        dp = 2 * R * (j + m + 1) * eval_jacobi(np.maximum(j - 1, 0), 1, m + 1, 2 * R * R - 1) * (j > 0)
        dL = (c + 1) / 2 * eval_jacobi(np.maximum(c - 1, 0), 1, 1, Z) * (c > 0)
        dr = (m * R ** np.maximum(m - 1, 0) * P + powr * dp) * L * self.norm * a
        dz = self.norm * powr * P * dL * a
        dt = -out * m * np.sin(m * T)
        return (V, dr, dz, dt)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--degree', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seconds', type=int, default=200)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    deadline = time.monotonic() + a.seconds
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    best = math.inf
    for tr in itertools.count():
        if time.monotonic() > deadline:
            break
        k = [4, 2, 6, 8][tr % 4]
        b = Basis(a.degree, k)
        if tr == 0:
            print('start', b.E, flush=True)
        if best < math.inf:
            maxn = best - 1
            minn = max(int(best * 0.86), int(math.comb(a.degree + 3, 3) / 4 * 0.7))
        else:
            minn = int(math.comb(a.degree + 3, 3) / 4 * 0.78)
            maxn = int(minn * 1.35)
        structures = []
        for t in range(400):
            ng = rng.integers(3, max(4, maxn // (4 * k)))
            c = [int(ng), int(rng.integers(1, 7)), int(rng.integers(1, 7)), int(rng.integers(0, 5)), int(rng.integers(0, 5)), int(rng.integers(0, 6)), int(rng.integers(0, 2))]
            counts = list(zip(['gen', 'ringA', 'ringB', 'eqA', 'eqB', 'axis', 'origin'], c))
            s = r.Structure('cylinder', k, True, True, counts)
            U = s.nshape + len(s.orbits)
            if minn <= s.N <= maxn and b.E <= U <= b.E + 15:
                structures.append((abs(U - b.E - 5) + rng.random(), s))
        if not structures:
            continue
        s = min(structures, key=lambda x: x[0])[1]
        p = s.start()
        p += rng.normal(0, 0.15, len(p))
        init = np.r_[p, np.full(len(s.orbits), math.sqrt(1 / s.N))]
        sol = r.solve(s, b, False, 4.0, init)
        print('try', tr, k, s.N, b.E, s.nshape + len(s.orbits), bool(sol), flush=True)
        if sol is None:
            continue
        u, w, res = sol
        X, ix = s.nodes(u)
        W = w[ix] * 2 * math.pi
        ok, mono, margin = verify('cylinder', a.degree, np.asarray(X), W)
        if not ok:
            continue
        from types import SimpleNamespace
        rr = SimpleNamespace(seconds=5.0, reduce_seconds=min(45.0, max(0.0, deadline - time.monotonic())), drops=10, check=False)
        s, u = r.reduce_rule('cylinder', s, b, u, False, rr, max(1, minn - 20))
        X, ix = s.nodes(u)
        W = r.split(s, u, False)[ix, 3] ** 2 * 2 * math.pi
        ok, mono, margin = verify('cylinder', a.degree, np.asarray(X), W)
        if not ok:
            continue
        best = s.N
        rid = f'CA-Y3-{a.degree:02d}-{s.N}-PI-MSYM'
        d = dict(id=rid, family='minimal_fully_symmetric', domain='cylinder', dimension=3, degree=a.degree, points=s.N, quality='PI', origin='found', status='numerical', author='ChatGPT (AI-assisted)', method=f'D{k} axial mirrors and horizontal reflection, stable Jacobi-Legendre invariant moment fit with randomized orbit structures {s.counts}.', reproduce=dict(script='code/cylinder_sym_high.py', seed=a.seed, command='python code/cylinder_sym_high.py ' + shlex.join(sys.argv[1:])), nodes=X, weights=W.tolist(), residual_reported=mono)
        (out / (rid + '.json')).write_text(dumps_rule(d))
        print('accepted', rid, mono, margin, flush=True)
if __name__ == '__main__':
    main()
