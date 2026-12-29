"""Fixed equal weights on the unit ball; positive gaps avoid orbit collapse."""
import argparse
import math
import shlex
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import ball_harmonic_search as bh
import ball_symmetric_search as bs
from rule_io import load_rule, write_rule

def fit(sys, orbits, maxeval=500, deadline=math.inf):
    R=len(orbits)
    N=bh.count(orbits)
    mass=np.array([bs.TYPES[o.kind][2]/N for o in orbits])
    raw=bh.pack(orbits)[R:]
    matrices=[]
    parts=[]
    off=0
    for o in orbits:
        k=len(o.params)
        if not k:
            matrices.append(np.zeros((0,0)))
            continue
        p=raw[off:off+k]
        off+=k
        # The original orbit coordinates may be ordered in either direction.
        # Positive gaps in that ordering prevent zero/equal absolute coordinates.
        order=np.argsort(p)
        M=np.zeros((k,k))
        M[order,:]=np.tril(np.ones((k,k)))
        gaps=np.linalg.solve(M,p)
        matrices.append(M)
        parts.extend(np.log(np.maximum(gaps,.001)))
    u=np.clip(np.array(parts),math.log(.001),math.log(20))
    def map_gaps(v):
        p=[]
        derivatives=[]
        off=0
        for M in matrices:
            k=len(M)
            g=np.exp(v[off:off+k])
            p.extend(M@g)
            derivatives.append(M*g)
            off+=k
        return np.array(p),derivatives
    if len(u)<sys.K-1 or sys.K*(len(u)+sys.K+4*R)>bh.memory_limit():
        return None,math.inf
    def fun(p):
        if time.monotonic()>deadline:
            raise TimeoutError
        raw,chain=map_gaps(p)
        parts=bh.unpack(orbits,np.r_[np.log(mass),raw])
        F,G=sys.averaged(np.array([x for x,_,_ in parts]))
        J=np.concatenate([m*G[:,j,:]@jac@chain[j] for j,(_,jac,m) in enumerate(parts)],axis=1)
        return (F@mass-sys.target)[1:],J[1:]
    cache=[None,None]
    def evaluate(p):
        if cache[0] is None or not np.array_equal(cache[0],p):
            cache[:]=[p.copy(),fun(p)]
        return cache[1]
    try:
        result=least_squares(lambda p:evaluate(p)[0],u,jac=lambda p:evaluate(p)[1],
                             max_nfev=maxeval,method='trf',x_scale='jac',bounds=(math.log(.001),math.log(20)),
                             ftol=2e-13,xtol=2e-13,gtol=2e-13)
        v=result.x.copy()
        r,J=fun(v)
    except (TimeoutError,ValueError,np.linalg.LinAlgError):
        return None,math.inf
    # Solver termination by gradient does not imply moment accuracy.
    # Polish using the underdetermined minimum-norm Newton step.
    for _ in range(12):
        if np.max(abs(r))<=2e-14 or time.monotonic()>deadline:
            break
        step=np.linalg.lstsq(J,-r,rcond=1e-14)[0]
        for alpha in (1.,.5,.25,.125):
            z=v+alpha*step
            if np.min(z)<math.log(.001) or np.max(z)>math.log(20):
                continue
            try:
                rr,JJ=fun(z)
            except TimeoutError:
                return None,math.inf
            if np.linalg.norm(rr)<np.linalg.norm(r):
                v,r,J=z,rr,JJ
                break
        else:
            break
    err=np.max(abs(r))
    print("fit",N,"variables",len(u),"eval",result.nfev,"max",err,flush=True)
    if err>1e-13:
        return None,err
    out=bh.decode(orbits,np.r_[np.log(mass),map_gaps(v)[0]])
    for o in out:
        o.weight=1/N
    if bh.validated(sys.n,out) is None:
        X,W=bs.expand(out)
        radii=np.linalg.norm(X,axis=1)
        nearest=cKDTree(X).query(X,k=2)[0][:,1]
        print("geometry or all-moment check failed", "N",len(W),"requested",N,"minsep",nearest.min(),"maxradius",radii.max(),"moment",bh.atlas.moment_residual('ball',sys.n,X,W),"symmetry",bh.atlas.rule_symmetry_key(dict(domain='ball',nodes=X,weights=W)),flush=True)
        return None,err
    return out,err

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--degree',type=int,required=True)
    a.add_argument('--family',choices=('equal_weights','theoretical_weights'),default='equal_weights')
    a.add_argument('--points',type=int,nargs='+',required=True)
    a.add_argument('--seed',type=int,default=42)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--seconds',type=int,default=240)
    a.add_argument('--skip-fits',type=int,default=0)
    a.add_argument('--from-rule',type=Path)
    a.add_argument('--largest-first',action='store_true')
    a.add_argument('--max-removals',type=int,default=10)
    p=a.parse_args()
    if not 3<=p.degree<=35 or p.seconds<=0 or p.skip_fits<0 or p.max_removals<0 or any(not 2<=n<=100000 for n in p.points):
        a.error('invalid degree, count or search budget')
    rng=np.random.default_rng(p.seed)
    sys=bh.HarmonicSystem(p.degree)
    p.out.mkdir(exist_ok=True,parents=True)
    deadline=time.monotonic()+p.seconds
    best=None
    started=0
    method=""
    if p.from_rule:
        src=load_rule(p.from_rule)
        if src["domain"]!="ball" or src["degree"]<p.degree or src["quality"]!="PI" or src["symmetry"]!="full":
            a.error("warm start must be a full-symmetric PI ball rule of sufficient degree")
        best=bs.orbits_of(np.asarray(src['nodes']),np.asarray(src['weights']))
        if max(o.weight for o in best)-min(o.weight for o in best)>1e-15*max(o.weight for o in best) or bh.validated(p.degree,best) is None:
            raise ValueError("Invalid warm start")
        started=bh.count(best)
        method=src.get("method","")
    attempt=0
    for target in ([] if best is not None else p.points):
        for kind in ('fcc','bcc','sc'):
            if time.monotonic()>deadline:
                break
            orig,method=bh.lambert_grid(p.degree,kind,target)
            # Purely uniform physical fill is one endpoint, the Lambert
            # distribution the other; use their midpoint as a cold start.
            for o in orig:
                x=o._abc(o.params)
                r=np.linalg.norm(x)
                if r:
                    s=(np.clip(2/math.pi*(math.asin(r)-r*math.sqrt(1-r*r)),0,1))**(1/3)
                    o.params*=.5*(1+s/r)
                    o.params*=1+rng.normal(0,.01)
                    o.params*=min(1,.999/np.linalg.norm(o._abc(o.params)))
                o.weight=1/bh.count(orig)
            attempt+=1
            if attempt<=p.skip_fits:
                continue
            print("start",kind,target,bh.count(orig),flush=True)
            out,err=fit(sys,orig,maxeval=300,deadline=deadline)
            if out is not None and (best is None or bh.count(out)<bh.count(best)):
                best=out
                started=bh.count(best)
                save(p, best, method)
            if best is not None:
                break
        if best is not None:
            break
    if best is not None:
        for iteration in range(p.max_removals):
            accepted=False
            for i in sorted(range(len(best)),key=lambda i:bs.TYPES[best[i].kind][2],reverse=p.largest_first)[:8]:
                if time.monotonic()>deadline:
                    break
                trial=best[:i]+best[i+1:]
                out,err=fit(sys,trial,maxeval=250,deadline=deadline)
                if out is not None:
                    best=out
                    save(p,best,f"Whole-orbit deletion {started} to {bh.count(best)}; "+method)
                    accepted=True
                    break
            if not accepted:
                break

def save(p,orbits,method):
    X,W=bh.validated(p.degree,orbits)
    N=len(W)
    tag = 'EQW' if p.family == 'equal_weights' else 'TW'
    rid=f'CA-B3-{p.degree:02d}-{N}-PI-{tag}'
    command=shlex.join(["python","code/ball_equal_gap_search.py","--degree",str(p.degree),"--family",p.family,"--points",*map(str,p.points),"--seed",str(p.seed),"--seconds",str(p.seconds),"--skip-fits",str(p.skip_fits),"--max-removals",str(p.max_removals),"--out","DIR"])
    if p.largest_first:
        command+=" --largest-first"
    if p.from_rule:
        src=load_rule(p.from_rule)
        prior=src.get("reproduce", {})
        command=command+" --from-rule "+shlex.quote(bh.provenance_path(p.from_rule))
        if prior.get("command"):
            command=prior["command"]+" && "+command
        seed=prior.get("seed")
        seeds=([seed] if isinstance(seed,int) else seed or [])+[p.seed]
    else:
        seeds=p.seed
    r=dict(id=rid,domain='ball',family=p.family,dimension=3,degree=p.degree,points=N,quality='PI',symmetry='full',origin='found',status='proposed',author='Cubature Atlas numerical search',method='Fixed equal weights, analytic complete invariant orthogonal moments, interior orbit parameters with positive coordinate-gap bounds. '+method,reproduce=dict(script='code/ball_equal_gap_search.py',seed=seeds,command=command),nodes=X.tolist(),weights=W.tolist())
    write_rule(p.out/(rid+'.json'),r)
    print("Accepted",rid,flush=True)
if __name__=='__main__':
    main()
