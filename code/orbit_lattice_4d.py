"""Fully symmetric PI rules on the tesseract from a lattice start in angle coordinates.

The start is the body-centred lattice (two cubic grids, the second in the cell centres) or one of its
two cubic parts, with all orbit nodes and weights free. After a bounded least-squares fit the orbits are
eliminated as in orbit_elim_4d.py, followed by basin hopping.

usage: python code/orbit_lattice_4d.py DEGREE SECONDS [--out DIR]
"""
import argparse, sys, time, math, pickle, itertools, collections
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, nnls
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(HERE.parent/'tools'))
import orbit_elim_4d as O
def lattice(dom, m, kind):
    """Orbit representation of the lattice with m points per direction."""
    half = lambda th: [(float(abs(np.cos(t))) if abs(np.cos(t))>1e-9 else 0.0, int(round(t*4*m/np.pi)), float(np.sin(t))) for t in th if t<=np.pi/2+1e-9]
    ga = half((np.arange(m)+.5)*np.pi/m); gb = half(np.arange(1,m)*np.pi/m)
    pts=[]
    if kind in ('bcc','a'): pts.append((ga,0))
    if kind=='bcc': pts.append((gb,0))
    if kind=='b': pts.append((gb,0))
    orbs={}
    for g,_ in pts:
        for c in itertools.combinations_with_replacement(range(len(g)),4):
            vals=[g[i][0] for i in c]; weight=math.prod(g[i][2] for i in c)
            cnt=collections.Counter(v for v in vals if v)
            zeros=sum(v==0 for v in vals)
            groups=sorted(cnt.items(), key=lambda a:-a[1])
            mult=tuple(n for _,n in groups)
            i=next(i for i,T in enumerate(dom.types) if T['mult']==mult and T['zeros']==zeros)
            t=[v for v,_ in groups]
            orbs[(i,tuple(t))]=weight*dom.types[i]['size']
    types=[k[0] for k in orbs]; t=[np.array(k[1]) for k in orbs]; w=np.array(list(orbs.values())); w/=w.sum()
    return O.Rule(types,w,t)
def fit(B, r, nfev):
    dom=B.dom; n=len(r.w); dims=[dom.types[i]['dof'] for i in r.types]; off=np.cumsum([n]+dims)
    b=np.zeros(B.m); b[0]=1
    def unpack(x): return x[:n], [x[off[o]:off[o+1]] for o in range(n)]
    def vals(t): return np.array([dom.types[i]['A']@u+dom.types[i]['b'] for i,u in zip(r.types,t)])
    def f(x):
        w,t=unpack(x); return B.eval(vals(t),False)[0]@w-b
    def J(x):
        w,t=unpack(x); Q,dQ=B.eval(vals(t),True)
        cols=[Q]+[w[o]*dQ[:,o,:]@dom.types[i]['A'] for o,i in enumerate(r.types) if dims[o]]
        return np.hstack(cols)
    x=np.concatenate([r.w]+r.t)
    lo=np.zeros(len(x)); hi=np.ones(len(x))
    x=np.clip(x,1e-12,1-1e-12)
    res=least_squares(f,x,J,bounds=(lo,hi),max_nfev=nfev,xtol=1e-15,ftol=1e-15,gtol=1e-15)
    w,t=unpack(res.x)
    return O.Rule(r.types,w,[u.copy() for u in t]), np.linalg.norm(f(res.x))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('degree', type=int); p.add_argument('seconds', type=float)
    p.add_argument('--out', default='results'); p.add_argument('--seed', type=int, default=1)
    a=p.parse_args()
    deg=a.degree
    dom=O.Box(); B=O.LegendreBasis(dom,deg)
    O.TOL=4e-11
    Path(a.out).mkdir(parents=True, exist_ok=True)
    command=f'python code/orbit_lattice_4d.py {deg} {int(a.seconds)} --seed {a.seed} --out results'
    end=time.monotonic()+a.seconds; rng=np.random.default_rng(a.seed); best=10**9
    def keep(x, tag):
        global best
        n=O.points(dom,x)
        if n<best and O.save(B,x,deg,a.out,a.seed,command):
            best=n
            with open(f'{a.out}/lattice-{deg}-{n}.pkl','wb') as f: pickle.dump(x,f)
    cands=[]
    for kind in ('bcc','a','b'):
        for m in range(4,26):
            r=lattice(dom,m,kind)
            if O.dofs(dom,r)>=B.m: cands.append((O.points(dom,r),kind,m)); break
    cands.sort()
    print('equations',B.m,'starts',cands,flush=True)
    for _,kind,m in cands:
        for size in (m,m+1):
            r0=lattice(dom,size,kind)
            for trial in range(3):
                if time.monotonic()>end: sys.exit()
                r=r0.copy()
                if trial:
                    r.t=[np.clip(u+rng.normal(0,.3/(size*trial),len(u)),0,1) for u in r.t]
                r,res=fit(B,r,300)
                print(kind,size,'trial',trial,'nodes',O.points(dom,r),'residual %.1e'%res,flush=True)
                if res>=1e-7: continue
                use=r.w>1e-12
                r=O.Rule([t for t,k in zip(r.types,use) if k], r.w[use], [t for t,k in zip(r.t,use) if k])
                s=O.solve(B,r,100)
                if s is None: continue
                s=O.eliminate(B,s,rng,min(end,time.monotonic()+600),.3,None,.7)
                print('  eliminated to',O.points(dom,s),flush=True)
                keep(s,'eliminated')
                s=O.hop(B,s,rng,min(end,time.monotonic()+900),lambda x: keep(x,'hop'))
                break
