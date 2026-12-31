#!/usr/bin/env python3
"""Search fully shared antipodal Gaussian degree-3/5 pairs."""
import argparse
from pathlib import Path
import shlex
import time

import numpy as np
from scipy.optimize import least_squares

import embedded_search as es


def fit(domain, n, k, rng, seconds, tries):
    """Use a linear expansion from orbit coordinates and masses to PairSystem."""
    d = es.intrinsic_dimension(domain)
    m = n // 2
    c = n % 2
    system = es.PairSystem(domain, 5, n, k)
    T = np.zeros((system.unknowns, m*d+m+c+k//2))
    for i in range(m):
        for j in range(d):
            T[2*i*d+j, i*d+j] = 1
            T[(2*i+1)*d+j, i*d+j] = -1
        T[system.offset+2*i, m*d+i] = .5*n
        T[system.offset+2*i+1, m*d+i] = .5*n
    if c:
        T[system.offset+n-1, m*d+m] = n
    for i in range(k//2):
        T[system.offset+n+2*i, m*d+m+c+i] = .5*k
        T[system.offset+n+2*i+1, m*d+m+c+i] = .5*k
    for t in range(tries):
        system.deadline = time.monotonic()+seconds
        p = rng.normal(size=(m,d))
        p[:d] = np.eye(d)*np.sqrt(d/2)
        p[d:] *= 1.3
        z = np.r_[p.ravel(), np.full(m+c, 1/(m+c)), np.full(k//2, 2/k)]
        bounds = (np.r_[np.full(m*d, -np.inf), np.zeros(m+c+k//2)], np.full(len(z), np.inf))
        try:
            f = least_squares(lambda a: system.evaluate(T@a), z,
                              jac=lambda a: system.evaluate(T@a, True)@T,
                              bounds=bounds, max_nfev=500, xtol=1e-14,
                              ftol=1e-14, gtol=1e-14)
        except es.Deadline:
            continue
        residual = np.max(np.abs(f.fun))
        print(domain, n, k, t, residual, flush=True)
        p, wh, wl = system.unpack(T@f.x)
        v = es.atlas.VOL[domain]
        result = es.pair_result(p, wh*v, wl*v, k)
        if residual <= es.atlas.RES_TOL and min(wh)>1e-5 and min(wl)>1e-5 and es.valid_pair(domain, 5, *result):
            return result
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', choices=['all', 'space_gauss','hyperspace_gauss'], default='all')
    parser.add_argument('--seed', type=int, default=325)
    parser.add_argument('--seconds', type=float, default=12)
    parser.add_argument('--tries', type=int, default=5)
    parser.add_argument('--odd-only', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    cmd = shlex.join(['python','code/embedded_gauss_central_search.py','--domain',args.domain,'--seed',str(args.seed),'--seconds',str(args.seconds),'--tries',str(args.tries),*(['--odd-only'] if args.odd_only else []),'--out','results'])
    for d, domain in [(3,'space_gauss'),(4,'hyperspace_gauss')]:
        if args.domain not in ('all',domain):
            continue
        counts = range(2*(2*d+1)+int(args.odd_only),2*(3*d+5),2)
        for n in counts:
            result = fit(domain,n,2*d,rng,args.seconds,args.tries)
            if result is None:
                continue
            record = es.candidate_record(domain,5,result,None,cmd,args.seed)
            record['reproduce']['script'] = 'code/embedded_gauss_central_search.py'
            record['method'] += ' Antipodal paired central fit with axial lower initialization.'
            es.write_rule(args.out/(record['id']+'.json'),record)
            print('FOUND',record['id'],flush=True)
            break


if __name__ == '__main__':
    main()
