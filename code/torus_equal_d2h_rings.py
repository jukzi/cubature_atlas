"""Fixed-weight D2h torus cubature from mixed meridional ring orbit layouts."""
import argparse
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
from round_equal_search import torus_basis
import build_atlas as atlas
from atlas_symmetry import rule_symmetry_key,best_symmetric_rule
from rule_io import write_rule

def residual_jacobian(z, U, V, w, blocks, order, j=False):
    """Drop the constant equation; all other invariant modes are independent."""
    iu = np.flatnonzero(np.isnan(U))
    iv = np.flatnonzero(np.isnan(V))
    nu = len(iu)
    u=U.copy()
    v=V.copy()
    u[iu]=z[:nu]
    v[iv]=z[nu:]
    theta=v[:,None]*order
    co=np.cos(theta)
    si=np.sin(theta)
    res=[]
    js=[]
    for m,C,S,rhs in blocks:
        F=co@C+si@S
        D=(-si*order)@C+(co*order)@S
        f=np.cos(m*u)
        df=-m*np.sin(m*u)
        res.extend((F*f[:,None]).T@w-rhs)
        if j:
            js.append(np.c_[(F[iu]*df[iu,None]*w[iu,None]).T,(D[iv]*f[iv,None]*w[iv,None]).T])
    return np.vstack(js)[1:] if j else np.array(res)[1:]

def meridian_quantiles(target):
    """Invert the normalized area CDF, pi * F(v) = v + sin(v)/2."""
    v = np.asarray(target).copy()
    for _ in range(6):
        v -= (v + .5*np.sin(v) - target) / (1 + .5*np.cos(v))
    return v

def run(q,seed,seconds,counts,out):
    rng=np.random.default_rng(seed)
    blocks=[b for b in torus_basis(q) if b[0]%2==0]
    M=sum(len(b[3]) for b in blocks)-1
    print('degree',q,'equations',M,flush=True)
    order=np.arange(q+1)
    end=time.monotonic()+seconds
    for N in reversed(counts):
        if time.monotonic()>end:
            break
        # Generic 8 points; four-node orbits on one coordinate plane;
        # two-point orbit on a meridian/azimuth axis intersection.
        layouts=[]
        for g in range(N//8+1):
            for p in range((N-8*g)//4+1):
                a=(N-8*g-4*p)//2
                if a<0 or a>4 or 8*g+4*p+2*a!=N or 2*g+p==0:
                    continue
                layouts.append((g,p,a))
        if q >= 17:
            # Start high-degree fits with generic orbits before concentrating
            # most of the nodes on symmetry planes.
            layouts.sort(reverse=True)
        if not layouts:
            continue
        low=np.inf
        until=min(end,time.monotonic()+seconds/len(counts))
        for attempt in range(5000):
            if time.monotonic()>until:
                break
            g,p,a=layouts[attempt%len(layouts)]
            typ=rng.integers(0,4,p)
            corners=rng.choice(4,size=a,replace=False)
            U=np.r_[np.full(g,np.nan),[0 if t==0 else np.pi/2 if t==1 else np.nan for t in typ],np.where(corners%2==0,0,np.pi/2)]
            V=np.r_[np.full(g,np.nan),[0 if t==2 else np.pi if t==3 else np.nan for t in typ],np.where(corners<2,0,np.pi)]
            iu=np.flatnonzero(np.isnan(U))
            iv=np.flatnonzero(np.isnan(V))
            nu=len(iu)
            nv=len(iv)
            w=np.r_[np.full(g,8),np.full(p,4),np.full(a,2)]/N
            # equal-area stratification of meridian: v+sin(v)/2.
            u0=(rng.permutation(nu)+rng.uniform(.1,.9,nu))*np.pi/(2*nu)
            target=(rng.permutation(nv)+rng.uniform(.1,.9,nv))*np.pi/nv
            v0=meridian_quantiles(target)
            z0=np.r_[u0,v0]
            def calc(z,j=False):
                return residual_jacobian(z,U,V,w,blocks,order,j)
            tol = 1e-14 if q >= 17 else 1e-12
            sol=least_squares(calc,z0,jac=lambda z:calc(z,True),method='lm' if len(z0)<=M else 'trf',max_nfev=250,ftol=tol,gtol=tol,xtol=tol)
            e=np.linalg.norm(sol.fun)
            if e<low:
                low=e
                print('N',N,'layout',g,p,a,'attempt',attempt,'res',e,flush=True)
            if e>1e-11:
                continue
            U[iu]=sol.x[:nu]
            V[iv]=sol.x[nu:]
            rows=[]
            for u,v in zip(U,V):
                xyz=np.array([(2+np.cos(v))*np.cos(u),(2+np.cos(v))*np.sin(u),np.sin(v)])
                xyz[abs(xyz)<1e-12]=0
                pts=np.unique(np.array([xyz*np.array(s) for s in itertools.product([-1,1],repeat=3)]),axis=0)
                rows.extend(pts)
            X=np.array(rows)
            if len(X)!=N or pdist(X).min()<1e-5:
                continue
            W=np.full(N,atlas.VOL['torus']/N)
            r=atlas.moment_residual('torus',q,X,W)
            rule=dict(domain='torus',nodes=X.tolist(),weights=W.tolist())
            sym=rule_symmetry_key(rule)
            if r>1e-12 or not best_symmetric_rule(rule):
                continue
            rid=f'CA-Q3-{q:02d}-{N}-PI-SEQW'
            rule.pop("_symkey", None)
            rule.pop("_symorder", None)
            rule.update(id=rid,family='symmetric_equal_weights',dimension=3,degree=q,points=N,quality='PI',origin='found',status='proposed',author='OpenAI Codex (AI-assisted)',symmetry=sym,method=f'Equal-mass meridian orbit fit with {g} generic, {p} plane, and {a} axial D2h orbits; area-stratified starts, fixed per-node weights, analytic Fourier moment Jacobian.',reproduce=dict(script='code/torus_equal_d2h_rings.py',seed=seed,command=f"python code/torus_equal_d2h_rings.py --degree {q} --seed {seed} --seconds {seconds} --counts {' '.join(map(str,counts))} --out results"))
            write_rule(out/(rid+'.json'),rule)
            print('SAVED',rid,'raw',r,'sep',pdist(X).min(),'sym',sym,flush=True)
            break
        print('DONE',N,low,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--seconds',type=int,required=True)
    p.add_argument('--counts',nargs='+',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    run(a.degree,a.seed,a.seconds,a.counts,a.out)
