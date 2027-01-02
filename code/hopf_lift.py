"""Lift an S2 cubature rule to S3 using the Hopf-map product construction.

Okuda (2015), arXiv:1506.08414; Lindblad (2025), DOI 10.1007/s00454-025-00805-7.
A fiber quadrature annihilates all nonzero phase frequencies through q;
its zero-frequency component is a polynomial on S2 of degree <= q//2.
The normalized surface measure pushes forward to normalized S2 measure.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def lift(base, degree, fiber_count=None):
    """Generate independent regular polygons in the complex Hopf fibers."""
    m = fiber_count or degree + 1
    p = np.asarray(base['nodes'], dtype=float)
    x, y, z, w = p.T
    # Stable section on either hemisphere; h(a,b)=(2 Re(a conj(b)),
    # 2 Im(a conj(b)), |a|^2-|b|^2).
    a = np.empty(len(p), complex)
    b = np.empty(len(p), complex)
    north = z >= 0
    a[north] = np.sqrt((1 + z[north]) / 2)
    b[north] = (x[north] - 1j*y[north]) / (2*a[north])
    b[~north] = np.sqrt((1 - z[~north]) / 2)
    a[~north] = (x[~north] + 1j*y[~north]) / (2*b[~north])
    phases = np.exp(2j*np.pi*np.arange(m)/m)
    if m % 2 == 0:
        phases[m//2:] = -phases[:m//2]
    A = (a[:, None]*phases).ravel()
    B = (b[:, None]*phases).ravel()
    nodes = np.column_stack((A.real, A.imag, B.real, B.imag))
    weights = np.repeat(w * (np.pi/2/m), m)
    return nodes, weights


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', required=True)
    ap.add_argument('--degree', type=int, required=True)
    ap.add_argument('--family', choices=('PI', 'EQW'), default='PI')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    base = json.loads(Path(args.base).read_text())
    if base['domain'] != 'sphere' or base['degree'] < args.degree//2 or base['quality'] != 'PI':
        ap.error('base must be a positive S2 rule exact through floor(degree/2)')
    X, W = lift(base, args.degree)
    if args.family == 'EQW' and np.ptp(W) > 1e-15*max(W):
        ap.error('base does not have equal weights')
    tag = 'MPC' if args.family == 'PI' else 'EQW'
    family = 'minimal_pointcount_for_degree_n_PI' if args.family == 'PI' else 'equal_weights'
    rid = f'CA-S3-{args.degree:02d}-{len(X)}-PI-{tag}'
    f = Path(args.out)/f'{rid}.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    cmd = f'python code/hopf_lift.py --base {args.base} --degree {args.degree} --family {args.family} --out {args.out}'
    old = base.get('reproduce', {})
    if old.get('command'):
        cmd = old['command'] + ' && ' + cmd
    r = dict(id=rid, family=family, domain='sphere3', dimension=4, degree=args.degree, points=len(X), quality='PI', origin='found', author='ChatGPT', method='Hopf-circle product (Okuda 2015, arXiv:1506.08414; Lindblad 2025, DOI 10.1007/s00454-025-00805-7), regular polygons of degree+1 vertices on each fiber, using base '+args.base+'. '+base.get('method',''), reproduce=dict(script='code/hopf_lift.py', seed=old.get('seed',0), command=cmd), nodes=np.column_stack((X,W)).tolist())
    if base.get('source'):
        r['source']='Derived from base rule: '+base['source']
    f.write_text(json.dumps(r, indent=1)+'\n')
    print(f)


if __name__ == '__main__':
    main()
