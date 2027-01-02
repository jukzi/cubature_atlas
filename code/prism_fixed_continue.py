"""Extend and thin complete D3h prism orbits for prescribed equal or density weights."""
import argparse
import shlex
import time
from pathlib import Path
import numpy as np
from prism_fixed_gap_search import System, fit, orbits, expand, load_rule, write_rule
from prism_fixed_orbit_refit import directions

def size(rows):
    return len(expand(rows)[0])

def ndof(rows):
    return sum(len(d)+z for d,z in directions(rows))

def add_orbit(rng,k):
    if k==0:
        b=[1/3]*3
    elif k<=2:
        t=rng.uniform(.012,.488)
        b=sorted([t,t,1-2*t])
    else:
        b=sorted(rng.dirichlet([1.2]*3))
    z=0 if k in (1,3) else rng.uniform(.12,.96)
    return [*b,z,0.]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--mode',choices=('TW','EQW'),default='TW')
    p.add_argument('--from-rule',type=Path,required=True)
    p.add_argument('--max-points',type=int,required=True)
    p.add_argument('--seconds',type=int,default=120)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--slack',type=int,default=0,help='extra positional degrees of freedom in the initial layouts')
    p.add_argument('--fit-seconds',type=int,default=12,help='maximum seconds per augmented fit; removal fits get half')
    p.add_argument('--orbit-sep',type=float,default=0.,help='minimum separation of canonical orbit representatives during fit')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    src=load_rule(a.from_rule)
    if src['domain']!='prism' or src['symmetry']!='full' or src['quality']!='PI':
        p.error('requires a positive interior fully symmetric prism rule')
    if a.degree<1 or a.seconds<1 or a.max_points<1 or a.slack<0 or a.fit_seconds<1 or a.orbit_sep<0:
        p.error('degree, time and max-points must be positive and slack nonnegative')
    q=a.degree
    rng=np.random.default_rng(a.seed)
    sys=System(q)
    initial=orbits(np.array(src['nodes']),np.array(src['weights']))
    if size(initial)!=src['points']:
        p.error('source cannot be reconstructed into complete D3h orbits')
    end=time.monotonic()+a.seconds
    cap=a.max_points
    a.out.mkdir(exist_ok=True,parents=True)
    best=None
    def save(sol):
        nonlocal cap,best
        rows,X,W=sol
        n=len(X)
        if n>cap:
            return False
        tag='STW' if a.mode=='TW' else 'SEQW'
        family='symmetric_theoretical_weights' if a.mode=='TW' else 'symmetric_equal_weights'
        rid=f'CA-W3-{q:02d}-{n}-PI-{tag}'
        root=Path(__file__).resolve().parents[1]
        source=a.from_rule.resolve()
        source_arg=source.relative_to(root) if source.is_relative_to(root) else a.from_rule
        cmd=shlex.join(['python','code/prism_fixed_continue.py','--degree',str(q),'--mode',a.mode,'--from-rule',str(source_arg),'--max-points',str(a.max_points),'--seconds',str(a.seconds),'--seed',str(a.seed),'--slack',str(a.slack),'--fit-seconds',str(a.fit_seconds),'--orbit-sep',str(a.orbit_sep),'--out',str(a.out)])
        # A committed proof is a reproducible immutable starting rule;
        # carry an earlier command chain only for unproved intermediate files.
        old={} if source.with_suffix('.proof').is_file() else src.get('reproduce',{})
        cmd=(old['command']+' && ' if old.get('command') else '')+cmd
        seed=old.get('seed')
        seeds=([seed] if isinstance(seed,int) else list(seed or []))+[a.seed]
        write_rule(a.out/(rid+'.json'),dict(id=rid,domain='prism',degree=q,dimension=3,points=n,family=family,quality='PI',symmetry='full',origin='found',status='proposed',author='Cubature Atlas numerical search',source='',method='D3h fixed-weight orbit continuation with independent added strata and whole-orbit deletion; positive barycentric gaps, orthonormal Dubiner/Legendre system. '+src.get('method',''),reproduce=dict(script='code/prism_fixed_continue.py',seed=seeds,command=cmd),nodes=X.tolist(),weights=W.tolist()))
        print('Accepted',rid,flush=True)
        cap=n-1
        best=rows
        return True
    attempt=0
    while time.monotonic()<end:
        attempt+=1
        if best is not None:
            rows=best.copy()
            orders=rng.permutation(len(rows))
            for j in orders:
                if time.monotonic()>end:
                    break
                r=np.delete(rows,j,axis=0)
                if ndof(r)<sys.K-1:
                    continue
                sol=fit(sys,r,a.mode,min(end,time.monotonic()+max(1,a.fit_seconds/2)),250,a.orbit_sep)
                if sol is not None and save(sol):
                    break
            else:
                best=None
            continue
        rows=initial.copy()
        if cap<size(rows) or (cap==size(rows) and ndof(rows)<sys.K-1):
            break
        goal=sys.K+a.slack+max(2,attempt%7+1)
        while ndof(rows)<goal and size(rows)<cap:
            r=np.vstack((rows,add_orbit(rng,int(rng.integers(0,5)))))
            if size(r)>cap:
                break
            rows=r
        if ndof(rows)<sys.K-1 or size(rows)>cap:
            continue
        print('try',attempt,'N',size(rows),'vars',ndof(rows),'K',sys.K,flush=True)
        sol=fit(sys,rows,a.mode,min(end,time.monotonic()+a.fit_seconds),450,a.orbit_sep)
        if sol is not None:
            save(sol)

if __name__=='__main__':
    main()
