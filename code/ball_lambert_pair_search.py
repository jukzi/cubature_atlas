"""Lambert lattice initialization with only antipodal symmetry retained."""
import argparse
import math
from pathlib import Path
import shlex
import time

import numpy as np
from scipy.spatial import cKDTree

from ball_harmonic_search import lambert_grid, bs, atlas, V, write_rule
from ball_central_search import ScaledSystem, mapped_fit


def pair_start(degree, kind, target, seed):
    orbits, method = lambert_grid(degree, kind, target)
    X, W = bs.expand(orbits)
    # Choose one representative of each pair; drop the singleton origin.
    # A small deterministic jitter breaks higher symmetry, but pairs remain exact.
    mask = np.array([next((a > 0 for a in p if a != 0), False) for p in X])
    X, W = X[mask], W[mask]
    rng = np.random.default_rng(seed)
    X += 0.015 * len(X)**(-1/3) * rng.normal(size=X.shape)
    r = np.linalg.norm(X, axis=1)
    X *= np.minimum(1, .999/r)[:,None]
    return X, W/(2*W.sum()), method


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--degree', type=int, required=True)
    ap.add_argument('--points', type=int, required=True)
    ap.add_argument('--starter', choices=('lambert-sc','lambert-bcc','lambert-fcc'), required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tries', type=int, default=3)
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    n = a.degree
    K = sum((l+1)*(l+2)//2 for l in range(0,n+1,2))
    if n < 1 or a.points < 2 or a.tries < 1 or a.seconds <= 0 or K*K+2*K*a.points > 5_000_000:
        ap.error('invalid arguments or dense budget exceeded')
    system = ScaledSystem(n if n%2==0 else n-1)
    end = time.monotonic() + a.seconds
    a.out.mkdir(parents=True,exist_ok=True)
    def fit(X,W):
        if len(X)*4 < K or K*K+4*K*len(X)>5_000_000 or time.monotonic()>end:
            return None
        try:
            X,W = mapped_fit(system,X,W,steps=160)
        except (ValueError,np.linalg.LinAlgError):
            return None
        P = np.vstack([X,-X])
        w = np.tile(W,2)*V
        if w.min()<=0 or np.max(np.linalg.norm(P,axis=1))>=1 or cKDTree(P).query(P,k=2)[0][:,1].min()<1e-5:
            return None
        if atlas.moment_residual('ball',n,P,w)>1e-12:
            return None
        return X,W
    best = None
    for i in range(a.tries):
        X,W,method = pair_start(n,a.starter.split('-')[1],round(a.points*1.1**i),a.seed+i)
        best = fit(X,W)
        if best is not None or time.monotonic()>end:
            break
    initial = None
    while best is not None:
        X,W=best
        P=np.vstack([X,-X]); w=np.tile(W,2)*V
        N=len(w)
        if initial is None:
            initial=N
        rid=f'CA-B3-{n:02d}-{N}-PI-MPC'
        command=shlex.join(['python','code/ball_lambert_pair_search.py','--degree',str(n),'--points',str(a.points),'--starter',a.starter,'--seed',str(a.seed),'--tries',str(a.tries),'--seconds',str(a.seconds),'--out','DIR'])
        rule=dict(id=rid,domain='ball',family='minimal_pointcount_for_degree_n_PI',dimension=3,degree=n,points=N,quality='PI',symmetry=atlas.rule_symmetry_key(dict(domain='ball',nodes=P,weights=w)),origin='found',status='proposed',author='Cubature Atlas numerical search',method=method+f'; jittered independent antipodal pairs (not full orbits), positive interior scaled Legendre fit; pair deletion {initial}→{N}.',reproduce=dict(script='code/ball_lambert_pair_search.py',seed=a.seed,command=command),nodes=P.tolist(),weights=w.tolist())
        write_rule(a.out/(rid+'.json'),rule)
        print('Accepted',rid,flush=True)
        best=None
        if time.monotonic()>end:
            break
        for j in np.argsort(W)[:a.tries]:
            best=fit(np.delete(X,j,axis=0),np.delete(W,j))
            if best is not None or time.monotonic()>end:
                break


if __name__=='__main__':
    main()
