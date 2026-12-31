"""Refit an existing embedded Gaussian pair at a smaller support or degree."""
import argparse
from pathlib import Path
import sys
import time
import shlex
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from embedded_gauss_odd import basis, interp, atlas, load_rule, write_rule

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--high',type=int,required=True)
    p.add_argument('--low',type=int,required=True)
    p.add_argument('--central',action='store_true')
    p.add_argument('--seconds',type=int,default=30)
    p.add_argument('--seed',type=int,default=941)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    src=load_rule(a.source)
    dom=src['domain']
    d=src['dimension']
    q=a.degree
    rng=np.random.default_rng(a.seed)
    X=np.asarray(src['nodes'])
    W=np.asarray(src['weights'])/atlas.VOL[dom]
    ix,V=zip(*src['embedding']['weights'])
    V=np.asarray(V)/atlas.VOL[dom]
    ix=list(ix)
    order=ix+[i for i in range(len(X)) if i not in ix]
    X,W=X[order],W[order]
    k0=len(V)
    scale=2 if a.central else 1
    if a.central:
        assert np.max(abs(X[::2]+X[1::2]))<1e-8
        X,W,V=X[::2],2*W[::2],2*V[::2]
        k0//=2
    n,k=a.high//scale,a.low//scale
    eh=np.array([e for e in interp.indices(q,d) if not a.central or sum(e)%2==0])
    el=np.array([e for e in interp.indices(q-2,d) if not a.central or sum(e)%2==0])
    rh=(eh.sum(1)==0).astype(float)
    rl=(el.sum(1)==0).astype(float)
    nd=n*d
    deadline=time.monotonic()+a.seconds
    best=np.inf
    while time.monotonic()<deadline:
        low_keep=np.sort(rng.choice(k0,k,replace=False,p=V/V.sum()))
        others=np.setdiff1d(np.arange(len(X)),low_keep)
        high_keep=rng.choice(others,n-k,replace=False,p=W[others]/W[others].sum())
        inds=np.r_[low_keep,high_keep]
        x=X[inds]+rng.normal(0,.01,(n,d))
        w=W[inds]
        v=V[low_keep]
        start=np.r_[x.ravel(),w/w.sum()*n,v/v.sum()*k]
        def ev(z,jac=False):
            if time.monotonic()>deadline:
                raise TimeoutError
            x=z[:nd].reshape(n,d)
            w=z[nd:nd+n]/n
            v=z[nd+n:]/k
            h,dh=basis(q,x,eh)
            l,dl=basis(q-2,x[:k],el)
            if not jac:
                return np.r_[h@w-rh,l@v-rl]
            J=np.zeros((len(eh)+len(el),nd+n+k))
            J[:len(eh),:nd]=(dh*w[None,:,None]).reshape(len(eh),nd)
            J[:len(eh),nd:nd+n]=h/n
            J[len(eh):,:k*d]=(dl*v[None,:,None]).reshape(len(el),k*d)
            J[len(eh):,nd+n:]=l/k
            return J
        try:
            s=least_squares(ev,start,jac=lambda z:ev(z,True),bounds=(np.r_[np.full(nd,-np.inf),np.full(n+k,1e-8)],np.inf),max_nfev=500,ftol=1e-13,gtol=1e-13,xtol=1e-13,x_scale='jac')
        except TimeoutError:
            break
        res=max(abs(s.fun))
        best=min(best,res)
        print(a.high,a.low,res,flush=True)
        if res>1e-12:
            continue
        x=s.x[:nd].reshape(n,d)
        w=s.x[nd:nd+n]/n
        v=s.x[nd+n:]/k
        if a.central:
            x=np.stack([x,-x],axis=1).reshape(2*n,d)
            w=np.repeat(w/2,2)
            v=np.repeat(v/2,2)
        w*=atlas.VOL[dom]
        v*=atlas.VOL[dom]
        if min(w)<1e-8 or min(v)<1e-8 or cKDTree(x).query(x,k=2)[0][:,1].min()<1e-6:
            continue
        if max(atlas.moment_residual(dom,q,x,w),atlas.moment_residual(dom,q-2,x[:a.low],v))>atlas.RES_TOL:
            continue
        if atlas.moment_residual(dom,q-1,x[:a.low],v)<=atlas.RES_TOL:
            continue
        rid=f"CA-E{d}-{q:02d}-{a.high}-PI-EMB"
        cmd=shlex.join(['python','code/embedded_gauss_warm.py',*sys.argv[1:sys.argv.index('--out')],'--out','results'])
        old=src['reproduce']
        record=dict(id=rid,family='embedded',domain=dom,dimension=d,degree=q,points=a.high,quality='PI',status='proposed',origin='found',author='Cubature Atlas numerical search',method='Joint Gaussian warm support reduction and Hermite moment refit. '+src['method'],reproduce=dict(script='code/embedded_gauss_warm.py',seed=[*np.atleast_1d(old.get('seed',a.seed)).tolist(),a.seed],command=old['command']+' && '+cmd),nodes=x.tolist(),weights=w.tolist(),embedding=dict(degree=q-2,points=a.low,weights=[[i,float(wi)] for i,wi in enumerate(v)],status='found',quality='PI'))
        a.out.mkdir(parents=True,exist_ok=True)
        write_rule(a.out/(rid+'.json'),record)
        return
    print('FAILED',a.high,a.low,best,flush=True)

if __name__=='__main__':
    main()
