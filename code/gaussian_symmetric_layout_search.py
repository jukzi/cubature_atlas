"""Search explicitly selected Gaussian signed-permutation orbit layouts."""
import argparse
import shlex
import time
from pathlib import Path

import numpy as np
import gaussian_symmetric_search as symmetric
from rule_io import write_rule


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain', choices=symmetric.DOMAINS, required=True)
    p.add_argument('--degree', type=int, required=True)
    p.add_argument('--layout', required=True, help='Semicolon-separated orbit shapes, e.g. 0;1;2;1,3')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--tries', type=int, default=20)
    p.add_argument('--seconds', type=float, default=60)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    d = symmetric.DOMAINS[a.domain]
    layout = [tuple(map(int, s.split(','))) if s != '0' else () for s in a.layout.split(';')]
    if any(p not in symmetric.orbit_types(d) for p in layout) or layout.count(()) > 1:
        p.error('invalid orbit layout')
    q = a.degree
    eq = symmetric.equations(d, q)
    n = symmetric.layout_points(d, layout)
    rng = np.random.default_rng(a.seed)
    deadline = time.monotonic() + a.seconds
    for _ in range(a.tries):
        if time.monotonic() > deadline:
            break
        u = symmetric.random_start(layout, d, q, rng)
        z, norm = symmetric.fit(layout, d, q, eq, u, min(deadline, time.monotonic()+max(2, a.seconds/a.tries)))
        print(n, layout, norm, flush=True)
        r = symmetric.valid(a.domain, q, layout, z) if z is not None else None
        if r is None:
            continue
        x, w = r
        name = f'CA-E{d}-{q:02d}-{n}-PI-MSYM'
        command = shlex.join(['python', 'code/gaussian_symmetric_layout_search.py', '--domain', a.domain, '--degree', str(q), '--layout', a.layout, '--seed', str(a.seed), '--tries', str(a.tries), '--seconds', str(a.seconds), '--out', 'results'])
        rec = dict(id=name, family=symmetric.FAMILY, domain=a.domain, degree=q,
                   dimension=d, points=n, quality='PI', nodes=x.tolist(), weights=w.tolist(),
                   status='proposed', origin='found', author='Cubature Atlas numerical search',
                   method='Fully signed-permutation symmetric orthonormal Hermite fit of a selected angularly diverse orbit layout, analytic Jacobian.',
                   reproduce=dict(script='code/gaussian_symmetric_layout_search.py', seed=a.seed, command=command))
        if not symmetric.atlas_symmetry.best_symmetric_rule(rec):
            continue
        a.out.mkdir(parents=True, exist_ok=True)
        write_rule(a.out/(name+'.json'),rec)
        print('FOUND',name,flush=True)
        return


if __name__ == '__main__':
    main()
