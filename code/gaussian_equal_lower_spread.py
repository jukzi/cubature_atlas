"""Reduce a Gaussian equal-weight rule and spread clustered trial nodes before acceptance."""
import argparse
import shlex
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from gaussian_equal_row_newton import fit, resize, replay_seeds
from gaussian_search import System, atlas, validated, load_rule, write_rule


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--degree', type=int, required=True)
    p.add_argument('--counts', type=int, nargs='+', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--seconds', type=int, default=120)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    src = load_rule(a.source)
    dom, d = src['domain'], src['dimension']
    rng = np.random.default_rng(a.seed)
    X = np.asarray(src['nodes'])
    end = time.monotonic() + a.seconds
    a.out.mkdir(parents=True, exist_ok=True)
    cap = src['points'] + 1
    for n in a.counts:
        if n >= cap or time.monotonic() >= end:
            continue
        x = resize(X.copy(), n, rng)
        s = System(d, a.degree, n, False, 'equal_weights')
        x, r = fit(s, x, min(end, time.monotonic()+10))
        print(n, r, flush=True)
        if r > 5e-13:
            continue
        best = cKDTree(x).query(x, k=2)[0][:,1].min()
        for _ in range(60):
            if best > 1e-4 or time.monotonic() >= end:
                break
            dist = cKDTree(x).query(x,k=2)[0][:,1]
            scale = np.clip(.03-dist, 0, .03)
            trial = x + rng.normal(0,1,x.shape)*scale[:,None]*rng.uniform(.25,1.5)
            y, r = fit(s, trial, min(end, time.monotonic()+5))
            sep = cKDTree(y).query(y,k=2)[0][:,1].min()
            if r <= 5e-13 and sep > best:
                best, x = sep, y
                print('spread', best, r, flush=True)
        w = np.full(n,1/n)
        if best <= 1e-4 or validated(dom,a.degree,x,w,'PI','equal_weights') is None:
            continue
        rid = f'CA-E{d}-{a.degree:02d}-{n}-PI-EQW'
        old = src.get('reproduce', {})
        cmd = shlex.join(['python','code/gaussian_equal_lower_spread.py','--source',str(a.source),'--degree',str(a.degree),'--counts',*map(str,a.counts),'--seed',str(a.seed),'--seconds',str(a.seconds),'--out',str(a.out)])
        rec = dict(id=rid,family='equal_weights',domain=dom,dimension=d,degree=a.degree,points=n,quality='PI',nodes=x.tolist(),weights=(w*atlas.VOL[dom]).tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Equal-weight moment-space Newton lower-degree reduction and close-pair spreading. '+src['method'],reproduce=dict(script='code/gaussian_equal_lower_spread.py',seed=replay_seeds(old.get('seed'),a.seed),command=old.get('command','')+' && '+cmd))
        write_rule(a.out/(rid+'.json'),rec)
        print('FOUND',rid,best,flush=True)
        X,cap=x,n


if __name__ == '__main__':
    main()
