"""Symmetric fixed-weight prism search via product seeds and independent orbit layouts."""
import argparse
import time
import itertools
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from prism_fixed_orbit_refit import ROOT, atlas, System, expand, orbits, fit, load_rule, write_rule

# Orbit sizes and free parameters: centroid, axis pair, median, median pair,
# general plane orbit, general reflected orbit.
SIZES = (1, 2, 3, 6, 6, 12)
DOF = (0, 1, 1, 2, 2, 3)

def layouts(n):
    def rec(k, remaining, pattern):
        if k == len(SIZES):
            if remaining == 0:
                yield tuple(pattern)
            return
        maxcount = remaining // SIZES[k]
        if k == 0:
            maxcount = min(1, maxcount)
        for count in range(maxcount + 1):
            yield from rec(k+1, remaining-count*SIZES[k], pattern+[count])
    yield from rec(0,n,[])

def start(pattern, rng):
    rows = []
    for k,m in enumerate(pattern):
        for _ in range(m):
            if k < 2:
                b = np.full(3,1/3)
            elif k < 4:
                t = rng.uniform(.025,.475)
                b = np.array([t,t,1-2*t])
            else:
                b = rng.dirichlet([1.5]*3)
            z = rng.uniform(.08,.95) if k in (1,3,5) else 0.
            rows.append([*sorted(b),z,SIZES[k]])
    return np.array(rows)

def weights(X, mode):
    if mode == 'EQW':
        return np.full(len(X),1/len(X))
    rho = np.sqrt(X[:,0]*X[:,1]*(1-X[:,0]-X[:,1])*(1-X[:,2]**2))
    return rho/rho.sum()

def valid(q,X,mode):
    W=weights(X,mode)
    return (atlas.margin('prism',X)>0 and cKDTree(X).query(X,k=2)[0][:,1].min()>1e-5
            and W.min()>0 and atlas.moment_residual('prism',q,X,W)<atlas.RES_TOL
            and atlas.rule_symmetry_key(dict(domain='prism',nodes=X,weights=W))=='full')

def products(q, mode):
    f = 'equal_weights' if mode=='EQW' else 'theoretical_weights'
    tr = sorted((p for p in (ROOT/'rules/atlas/sym'/f/'triangle').glob('CA-*.json') if int(p.stem.split('-')[2])>=q),key=lambda p:int(p.stem.split('-')[3]))
    iv = sorted((p for p in (ROOT/'rules/literature/1d/interval/sym'/('equal_weights_1874' if mode=='EQW' else 'theoretical_weights_2026')).glob('CA-*.json') if int(p.stem.split('-')[2])>=q),key=lambda p:int(p.stem.split('-')[3]))
    if tr and iv:
        t,z = load_rule(tr[0]),load_rule(iv[0])
        X = np.array([[x,y,u] for x,y in t['nodes'] for u, in z['nodes']])
        return X, [tr[0],iv[0]]
    return None,[]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--max-points',type=int,required=True)
    p.add_argument('--mode',choices=('EQW','TW'),required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--warm-rule',type=Path,help='optional previous full-symmetry fixed-weight candidate')
    p.add_argument('--dense-start',action='store_true',help='start near max-points with excess positional freedom')
    p.add_argument('--positive-gaps',action='store_true',help='alternate interior-oriented barycentric parameterization')
    a=p.parse_args()
    q=a.degree
    if not 3<=q<=8 or a.max_points<2 or a.seconds<1:
        p.error('degree must be 3–8, max-points >= 2 and seconds >= 1')
    if a.positive_gaps:
        from prism_fixed_gap_search import fit as refit
    else:
        refit=fit
    rng=np.random.default_rng(a.seed)
    sys=System(q)
    end=time.monotonic()+a.seconds
    cap=a.max_points
    lo = max(2, (q+1)**2//3)
    a.out.mkdir(parents=True,exist_ok=True)
    def save(X, source):
        nonlocal cap
        n=len(X)
        if n>cap or not valid(q,X,a.mode):
            return False
        W=weights(X,a.mode)
        tag='SEQW' if a.mode=='EQW' else 'STW'
        rid=f'CA-W3-{q:02d}-{n}-PI-{tag}'
        cmd=f'python code/prism_fixed_product_search.py --degree {q} --max-points {a.max_points} --mode {a.mode} --seed {a.seed} --seconds {a.seconds} --out {a.out}'
        if a.warm_rule:
            cmd = load_rule(a.warm_rule).get('reproduce',{}).get('command','')+' && '+cmd+' --warm-rule '+str(a.warm_rule)
            source += ' '+load_rule(a.warm_rule).get('method','')
        if a.positive_gaps:
            cmd += ' --positive-gaps'
        if a.dense_start:
            cmd += ' --dense-start'
        write_rule(a.out/(rid+'.json'),dict(id=rid,domain='prism',degree=q,dimension=3,points=n,family='symmetric_equal_weights' if a.mode=='EQW' else 'symmetric_theoretical_weights',quality='PI',symmetry='full',origin='found',status='proposed',author='Cubature Atlas numerical search',source='',method='D3h fixed-weight independent orbit layout, orthogonal Dubiner/Legendre refit. '+source,reproduce=dict(script='code/prism_fixed_product_search.py',seed=a.seed,command=cmd),nodes=X.tolist(),weights=W.tolist()))
        print('Accepted',rid,flush=True)
        cap=n-1
        return True
    if a.warm_rule:
        prev=load_rule(a.warm_rule)
        X=np.array(prev['nodes'])
        if prev['domain']!='prism' or prev['degree']<q or prev['symmetry']!='full':
            p.error('warm rule must be full-symmetric prism at sufficient degree')
        rows=orbits(X,np.array(prev['weights']))
        best=None
        best_sep=0.
        for trial in range(16):
            if time.monotonic()>end-a.seconds*.2:
                break
            if trial==0:
                initial=rows
            else:
                # Perturb one orbit at a time, keeping exact repeated
                # barycentric values in median and centroid orbits.
                initial=rows.copy()
                for r in initial:
                    b=r[:3]
                    if b[0]!=b[2]:
                        shift=rng.normal(0,.15,size=3)
                        if b[0]==b[1]:
                            shift[1]=shift[0]
                        if b[1]==b[2]:
                            shift[2]=shift[1]
                        b*=np.exp(shift)
                        b/=b.sum()
                    if r[3]!=0:
                        r[3]=np.clip(r[3]+rng.normal(0,.06),.001,.999)
            sol=refit(sys,initial,a.mode,min(end,time.monotonic()+3),300)
            if sol and valid(q,sol[1],a.mode):
                sep=cKDTree(sol[1]).query(sol[1],k=2)[0][:,1].min()
                if sep>best_sep:
                    best,best_sep=sol[1],sep
        if best is not None:
            save(best,'Warm fixed-weight orbit refit of '+prev['id'])
        return
    X, paths=products(q,a.mode)
    if X is not None and valid(q,X,a.mode):
        save(X,'Exact triangle × interval product: '+', '.join(str(p.relative_to(ROOT)) for p in paths))
        # Repeated reductions may traverse larger intermediate arrays, but
        # only a candidate meeting the requested cap may be emitted.
        rows=orbits(X,weights(X,a.mode))
        product_end=min(end,time.monotonic()+a.seconds*.28)
        while len(X)<=max(2*cap,cap+12) and time.monotonic()<product_end:
            for j in rng.permutation(len(rows)):
                if time.monotonic()>product_end:
                    break
                if len(rows)<2:
                    break
                sol=refit(sys,np.delete(rows,j,axis=0),a.mode,min(product_end,time.monotonic()+2),100)
                if sol is not None:
                    rows,X,W=sol
                    save(X,'Product-orbit deletion and refit from '+', '.join(str(p.relative_to(ROOT)) for p in paths))
                    break
            else:
                break
            if len(rows)<2:
                break
    # Search near equation-count scale, but also cheaper counts, across
    # independent layouts, including many small axial/median orbits.
    mid=cap if a.dense_start else min(cap,max(lo,sys.K*3))
    ns=sorted(range(2,cap+1),key=lambda n:(abs(n-mid),n))
    for rep in range(10):
        for n in ns:
            if time.monotonic()>end:
                return
            if n>cap:
                continue
            pat=[p for p in layouts(n) if sum(x*y for x,y in zip(p,DOF))>=sys.K-1]
            rng.shuffle(pat)
            pat.sort(key=lambda p:abs(sum(x*y for x,y in zip(p,DOF))-(sys.K+(6 if a.dense_start else 1))))
            for pattern in pat[:3]:
                if time.monotonic()>end:
                    return
                sol=refit(sys,start(pattern,rng),a.mode,min(end,time.monotonic()+1.5),120)
                if sol and save(sol[1],'Independent full-symmetry orbit-count layout '+str(pattern)):
                    break
if __name__=='__main__':
    main()
