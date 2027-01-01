"""Fixed-weight signed-permutation Gaussian cubature search."""
import argparse,time,shlex
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from gaussian_symmetric_search import (orbit_size, layout_points, parameters, equations,
    invariant_system, layouts, expand, random_start, DOMAINS)
from gaussian_search import validated, atlas, write_rule

def fit_layout(layout, d, q, n, eq, rng):
    """Fit one independent fixed-mass orbit layout; nonfinite trials are invalid."""
    co, st = parameters(layout, d)
    inds = np.array([i for o, p in enumerate(layout)
                     for i in range(st[o], st[o]+len(p))], int)
    masses = np.array([st[o]+len(p) for o, p in enumerate(layout)], int)
    z = random_start(layout, d, q, rng)
    z[masses] = np.array([orbit_size(d, p)/n for p in layout])
    if not np.all(np.isfinite(z)) or np.any(z[masses] <= 0):
        raise FloatingPointError("nonfinite orbit start or invalid fixed mass")

    def f(x, jac=False):
        if not np.all(np.isfinite(x)):
            raise FloatingPointError("nonfinite orbit coordinates")
        z[inds] = x
        r, J = invariant_system(z, co, st, eq, q)
        # Inspect the actual residual and Jacobian, not an arbitrary radius cap.
        if not np.all(np.isfinite(r)) or not np.all(np.isfinite(J)):
            raise FloatingPointError("nonfinite invariant residual or Jacobian")
        return J[1:, inds] if jac else r[1:]

    r = least_squares(f, z[inds], jac=lambda x: f(x, True),
                      bounds=(0, np.inf), max_nfev=100,
                      gtol=1e-12, ftol=1e-12, xtol=1e-12)
    z[inds] = r.x
    # Re-evaluate the selected result rather than accepting a stale r.fun.
    v = float(np.max(np.abs(f(r.x))))
    return z, v


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--domain',choices=DOMAINS,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--min-n',type=int,required=True)
    p.add_argument('--max-n',type=int,required=True)
    p.add_argument('--seed',type=int,default=5)
    p.add_argument('--seconds',type=int,default=90)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    d,q=DOMAINS[a.domain],a.degree
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    eq=equations(d,q)
    a.out.mkdir(parents=True,exist_ok=True)
    completed = 0
    failed = 0
    last_failure = None
    for n in range(a.min_n,a.max_n+1):
        if time.monotonic() > end:
            break
        for lay in layouts(d,n,len(eq)-1,n,min(end,time.monotonic()+.2),q):
            if time.monotonic()>end:
                break
            if sum(map(len,lay))<len(eq)-1:
                continue
            try:
                z, v = fit_layout(lay, d, q, n, eq, rng)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                # A singular or nonfinite trial does not invalidate independent
                # layouts. Keep real technical failures distinct from misses.
                failed += 1
                last_failure = exc
                print(f"N={n}: orbit fit {type(exc).__name__}: {exc}; trying next layout", flush=True)
                continue
            completed += 1
            print(n,lay,v,flush=True)
            if v>1e-11:
                continue
            x,w=expand(lay,d,z)
            w=np.full(len(x),1/n)
            residual=validated(a.domain,q,x,w,'PI','equal_weights')
            if residual is None:continue
            name=f'CA-E{d}-{q:02d}-{n}-PI-EQW'
            command=shlex.join(['python','code/gaussian_equal_orbits.py','--domain',a.domain,'--degree',str(q),'--min-n',str(a.min_n),'--max-n',str(a.max_n),'--seed',str(a.seed),'--seconds',str(a.seconds),'--out','results'])
            rec=dict(id=name,family='equal_weights',domain=a.domain,degree=q,dimension=d,points=n,quality='PI',nodes=x.tolist(),weights=(w*atlas.VOL[a.domain]).tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Fixed mass fully signed-permutation invariant Hermite orbit fitting.',reproduce=dict(script='code/gaussian_equal_orbits.py',seed=a.seed,command=command))
            write_rule(a.out/(name+'.json'),rec)
            print('FOUND',name,residual,flush=True)
            return
    if failed:
        print(f"Completed {completed} orbit fits; skipped {failed} invalid numerical trials.", flush=True)
        if completed == 0:
            raise RuntimeError("no valid numerical orbit fit completed") from last_failure


if __name__=='__main__':main()
