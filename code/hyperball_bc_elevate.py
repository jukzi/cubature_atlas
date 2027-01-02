"""Elevate an existing B4 volume rule with replacement boundary trace and extra interior orbits."""
import argparse
import time
import sys
import json
from pathlib import Path
import numpy as np
import hyperball_orbit_reduce as h
from rule_io import load_rule, write_rule
from hyperball_orbit_reduce import basis, radial_moment, TEMPLATES, orbit_moments_jac

class Fit(h.Fit):
    """Use the established B4 fitter, freezing boundary coordinates but not volume masses."""

    def __init__(self, degree, protect=False):
        self.protect = protect
        self.powers = basis(degree)
        self.targets = np.array([float(radial_moment(tuple(map(int, a)), False)) for a in self.powers])
        self.scale = 1 / self.targets

    def solve(self, cfg_idx, v0, nfev=60, fixed=None, frozen=None):
        cfg = [TEMPLATES[i] for i in cfg_idx]
        sizes = np.array([len(p) for _, _, _, p in cfg])
        patterns = np.zeros((len(cfg), max(sizes), 4), dtype=int)
        offsets = np.cumsum([0] + [k + 1 for _, k, _, _ in cfg])
        multiplicity = np.zeros((len(cfg), offsets[-1]))
        for i, (_, k, labels, perm) in enumerate(cfg):
            patterns[i, :sizes[i]] = perm
            for j in range(1, k + 1):
                multiplicity[i, offsets[i] + j] = labels.count(j)
        limit = np.full(len(cfg), 0.9999)
        if self.protect:
            rad = multiplicity @ (v0 * v0)
            frozen = np.zeros(len(v0), dtype=bool)
            for i in range(len(cfg)):
                if rad[i] > 1 - 1e-08:
                    limit[i] = 1 + 1e-09
                    frozen[offsets[i] + 1:offsets[i + 1]] = True

        def evaluate(v):
            res, jac = orbit_moments_jac(self.powers, self.targets, self.scale, patterns, offsets, sizes, v)
            outside = multiplicity @ (v * v) - limit
            penalty = 2 * multiplicity * v
            penalty[outside < 0] = 0
            return (np.r_[res, np.maximum(outside, 0)], np.vstack((jac, penalty)))
        v = np.clip(v0, 1e-09, None)
        if fixed is not None:
            v[fixed[0]] = fixed[1]
        lam = 1e-06
        res, jac = evaluate(v)
        cost = np.linalg.norm(res)
        for it in range(nfev):
            if cost < 1e-14:
                break
            jr = jac * v
            if frozen is not None:
                jr[:, frozen] = 0
            if fixed is not None:
                jr[:, fixed[0]] = 0
            while True:
                m = jr @ jr.T + lam * np.eye(len(res))
                step = -jr.T @ np.linalg.solve(m, res)
                step = np.clip(step, -0.5, 1.0)
                trial = v * (1 + step)
                r2, j2 = evaluate(trial)
                c2 = np.linalg.norm(r2)
                if c2 < cost:
                    v, res, jac, cost = (trial, r2, j2, c2)
                    lam = max(lam / 5, 1e-14)
                    break
                lam *= 8
                if lam > 100000000.0:
                    break
            if lam > 100000000.0:
                break

        class fit:
            fun = res
            x = v
        return (fit, cfg)

def rad(o):
    return sum((h.TEMPLATES[o[0]][2].count(j + 1) * v * v for j, v in enumerate(o[1][1:])))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--trace', type=Path)
    p.add_argument('--reduce', action='store_true')
    p.add_argument('--direct', action='store_true')
    p.add_argument('--degree', type=int, required=True)
    p.add_argument('--seconds', type=int, default=80)
    p.add_argument('--seed', type=int, default=62513)
    p.add_argument('--boundary-fractions', default='0.016,0.025,0.04,0.06,0.085',
                   help='Comma-separated candidate fractions of total volume mass on the independent boundary trace')
    p.add_argument('--fit-evaluations', type=int, default=180,
                   help='Maximum LM iterations for each direct or new-trace fit')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.direct:
        raw = load_rule(a.source)
        oo = h.orbits_of(np.array(raw['nodes']), np.array(raw['weights']))
        mass = sum((v[0] for _, v, _ in oo))
        cur = [(i, [v[0] / mass, *v[1:]]) for i, v, _ in oo]
        f = Fit(a.degree, True)
        stop = time.monotonic() + a.seconds
        a.out.mkdir(parents=True, exist_ok=True)
        while time.monotonic() < stop:
            for j, o in enumerate(cur):
                if rad(o) > 1 - 1e-08:
                    continue
                sub = cur[:j] + cur[j + 1:]
                idx, v = h.pack(sub)
                z, _ = f.solve(idx, v, a.fit_evaluations)
                err = np.max(abs(z.fun))
                print(sum((TEMPLATES[i][0] for i in idx)), err, flush=True)
                if err >= 1e-13:
                    continue
                cur = h.split(idx, z.x)
                X, W = h.expansion([TEMPLATES[i] for i in idx], z.x)
                W *= np.pi ** 2 / 32
                rid = f'CA-B4-{a.degree:02d}-{len(X)}-PI-SBP'
                cmd = raw['reproduce']['command'] + ' && ' + f'python code/hyperball_bc_elevate.py --direct --source {a.source} --degree {a.degree} --seconds {a.seconds} --fit-evaluations {a.fit_evaluations} --out results'
                r = dict(id=rid, domain='hyperball', family='boundary_collocated', dimension=4, degree=a.degree, points=len(X), quality='PI', origin='found', status='proposed', symmetry='full', author='Cubature Atlas numerical search', nodes=X.tolist(), weights=W.tolist(), method='Unranked interior B4 orbit deletion with fixed boundary coordinates and free volume masses; ' + raw['method'], reproduce=dict(script='code/hyperball_bc_elevate.py', seed=raw['reproduce']['seed'], command=cmd))
                write_rule(a.out / (rid + '.json'), r)
                break
            else:
                break
        return
    if a.reduce:
        raw = load_rule(a.source)
        h.Fit = Fit
        sys.argv = ['hyperball_orbit_reduce', str(a.source), '--degree', str(a.degree), '--protect', '--seconds', str(a.seconds), '--nfev', '150', '--tries', '30', '--merge', '30', '--fade', '20', '--out', str(a.out)]
        h.main()
        for path in a.out.glob('CA*.json'):
            r = json.loads(path.read_text())
            r['author'] = 'Cubature Atlas numerical search'
            r['method'] = 'Fixed boundary coordinates with independent volume mass adjustment and B4 orbit reduction; ' + raw['method']
            r['reproduce'] = {'script': 'code/hyperball_bc_elevate.py', 'seed': raw.get('reproduce', {}).get('seed', a.seed), 'command': raw.get('reproduce', {}).get('command', '') + ' && ' + f'python code/hyperball_bc_elevate.py --reduce --source {a.source} --degree {a.degree} --seconds {a.seconds} --fit-evaluations {a.fit_evaluations} --out results'}
            path.write_text(json.dumps(r, indent=1) + '\n')
        return
    if not a.trace:
        p.error('--trace required unless --reduce')
    fractions = [float(v) for v in a.boundary_fractions.split(',')]
    if not fractions or not all(0 < v < .5 for v in fractions):
        p.error('--boundary-fractions requires fractions strictly between 0 and 0.5')
    rng = np.random.default_rng(a.seed)
    d = load_rule(a.source)
    t = load_rule(a.trace)
    old = h.orbits_of(np.array(d['nodes']), np.array(d['weights']))
    tr = h.orbits_of(np.array(t['nodes']), np.array(t['weights']))
    old = [(i, v) for i, v, c in old]
    tr = [(i, v) for i, v, c in tr]
    inner = [o for o in old if rad(o) < 1 - 1e-08]
    ib = sum((o[1][0] for o in inner))
    tb = sum((o[1][0] for o in tr))
    f = Fit(a.degree, True)
    stop = time.monotonic() + a.seconds
    best = 10 ** 9
    a.out.mkdir(parents=True, exist_ok=True)
    for k in range(50):
        if time.monotonic() > stop:
            break
        fraction = fractions[k % len(fractions)]
        extras = k // len(fractions)
        arr = [(i, [v[0] / ib * (1 - fraction) * 0.995, *v[1:]]) for i, v in inner] + [(i, [v[0] / tb * fraction, *v[1:]]) for i, v in tr]
        for j in range(extras):
            i, v = inner[int(rng.integers(len(inner)))]
            x = np.array(v[1:])
            x *= rng.uniform(0.75, 0.95)
            arr.append((i, [0.005 / (extras or 1), *x]))
        if not extras:
            arr = [(i, [v[0] / sum((x[1][0] for x in arr)), *v[1:]]) for i, v in arr]
        idx, v = h.pack(arr)
        z, _ = f.solve(idx, v, a.fit_evaluations)
        err = np.max(abs(z.fun))
        X, W = h.expansion([h.TEMPLATES[i] for i in idx], z.x)
        print(k, len(X), err, flush=True)
        if err > 1e-13 or len(X) >= best:
            continue
        best = len(X)
        W *= np.pi ** 2 / 32
        rid = f'CA-B4-{a.degree:02d}-{len(X)}-PI-SBP'
        cmd = d.get('reproduce', {}).get('command', '') + ' && ' + f'python code/hyperball_bc_elevate.py --source {a.source} --trace {a.trace} --degree {a.degree} --seconds {a.seconds} --seed {a.seed} --boundary-fractions {a.boundary_fractions} --fit-evaluations {a.fit_evaluations} --out results'
        write_rule(a.out / (rid + '.json'), dict(id=rid, domain='hyperball', family='boundary_collocated', dimension=4, degree=a.degree, points=len(X), quality='PI', origin='found', status='proposed', symmetry='full', author='Cubature Atlas numerical search', nodes=X.tolist(), weights=W.tolist(), method='Degree elevation via fixed new positive S3 trace and moving B4 interior orbits; ' + d['method'], reproduce=dict(script='code/hyperball_bc_elevate.py', seed=a.seed, command=cmd)))
        print('FOUND', rid, flush=True)
if __name__ == '__main__':
    main()
