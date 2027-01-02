"""Equal-weight Gaussian continuation using the small moment-space Gram matrix."""
import argparse, math, shlex, time
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.spatial import cKDTree
from gaussian_search import System, atlas, validated, load_rule, write_rule

def replay_seeds(value, seed):
    """Preserve prior integer seed values without nesting lists."""
    if isinstance(value, (tuple, list)):
        return [v for item in value for v in replay_seeds(item, None)] + ([] if seed is None else [seed])
    return ([] if value is None else [value]) + ([] if seed is None else [seed])

def fit(s,x,end):
    z=s.pack(x,np.full(s.n,1/s.n))
    best=np.max(np.abs(s.evaluate(z)))
    damp=1e-6
    f=s.evaluate(z)
    for it in range(120):
        if time.monotonic()>end or best<2e-14:
            break
        J=s.evaluate(z,True)
        g=J@J.T
        diag=np.maximum(np.diag(g),1e-25)**.5
        g=g/diag[:,None]/diag[None,:]
        for trial in range(10):
            try:
                y=solve(g+damp*np.eye(len(g)),-f/diag,assume_a='pos',check_finite=False)
            except Exception:
                damp*=10
                continue
            delta=J.T@(y/diag)
            norm=np.max(np.linalg.norm(delta.reshape(-1,s.d),axis=1))
            delta*=min(1.,.25/max(norm,1e-12))
            v=z+delta
            r=s.evaluate(v)
            if np.linalg.norm(r)<np.linalg.norm(f):
                z=v
                f=r
                best=np.max(np.abs(f))
                damp=max(1e-13,damp*.3)
                break
            damp=min(1e8,damp*10)
        else:
            break
    return s.expand(z)[0],best

def resize(X,n,rng):
    # Preserve the rare high-radius points when reducing a Gaussian rule.
    while len(X)>n:
        rad=np.linalg.norm(X,axis=1)
        near=cKDTree(X).query(X,k=2)[0][:,1]
        ids=np.argsort(near*(1+rad**4))[:max(5,len(X)//5)]
        i=int(rng.choice(ids))
        X=np.delete(X,i,0)
    if len(X)<n:
        add=n-len(X)
        k=add//len(X)
        rem=add%len(X)
        idx=np.r_[np.tile(np.arange(len(X)),k),rng.choice(len(X),rem,replace=False)].astype(int)
        X=np.vstack((X,X[idx]+rng.normal(0,.025,(add,X.shape[1]))))
        X+=rng.normal(0,.01,X.shape)
    return X

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--counts',type=int,nargs='+',required=True)
    p.add_argument('--seed',type=int,default=125)
    p.add_argument('--seconds',type=int,default=120)
    p.add_argument('--fit-seconds',type=float,default=30)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    src=load_rule(a.source)
    dom,d=src['domain'],src['dimension']
    target=a.degree
    rng=np.random.default_rng(a.seed)
    X=np.asarray(src['nodes'])
    end=time.monotonic()+a.seconds
    cap=float('inf')
    source=src
    a.out.mkdir(parents=True,exist_ok=True)
    for n in a.counts:
        if n>=cap or time.monotonic()>end:
            continue
        x=resize(X.copy(),n,rng)
        # When raising the degree, first restore the lower constraints.
        if target>source['degree']:
            s=System(d,source['degree'],n,False,'equal_weights')
            x,r=fit(s,x,min(end,time.monotonic()+a.fit_seconds*.3))
            print('warm',n,r,flush=True)
        s=System(d,target,n,False,'equal_weights')
        x,r=fit(s,x,min(end,time.monotonic()+a.fit_seconds))
        sep=cKDTree(x).query(x,k=2)[0][:,1].min()
        print('target',target,n,r,sep,flush=True)
        w=np.full(n,1/n)
        if r>5e-13 or sep<1e-4 or validated(dom,target,x,w,'PI','equal_weights') is None:
            continue
        rid=f'CA-E{d}-{target:02d}-{n}-PI-EQW'
        old=src['reproduce']
        cmd=shlex.join(['python','code/gaussian_equal_row_newton.py','--source',str(a.source),'--degree',str(target),'--counts',*map(str,a.counts),'--seed',str(a.seed),'--seconds',str(a.seconds),'--fit-seconds',str(a.fit_seconds),'--out',str(a.out)])
        rec=dict(id=rid,family='equal_weights',domain=dom,dimension=d,degree=target,points=n,quality='PI',nodes=x.tolist(),weights=(w*atlas.VOL[dom]).tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Equal-weight Gaussian count continuation with damped moment-space Hermite Newton steps. '+src['method'],reproduce=dict(script='code/gaussian_equal_row_newton.py',seed=replay_seeds(old['seed'],a.seed),command=old['command']+' && '+cmd))
        write_rule(a.out/(rid+'.json'),rec)
        print('FOUND',rid,flush=True)
        X=x
        cap=n
        source=rec
if __name__=='__main__':main()
