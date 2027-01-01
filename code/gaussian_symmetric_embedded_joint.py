"""Find positive embedded Gaussian rules from independent B_d orbit layouts.

The two rules share all selected complete orbits with independent weights.
"""
import argparse
import itertools
import math
import shlex
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import gaussian_symmetric_search as gs
from rule_io import write_rule
from embedding import validate
from symmetric_embedding import is_symmetric_embedded, subrules


def record(d,q,lay,u,subset,v,seed,cmd,out):
    dom = {3:'space_gauss',4:'hyperspace_gauss'}[d]
    x,w=gs.expand(lay,d,u)
    low_layout=[lay[j] for j in subset]
    y,v=gs.expand(low_layout,d,v)
    distance,indices=cKDTree(x).query(y)
    if np.max(distance)>1e-10 or len(set(indices))!=len(y) or len(y)>=len(x):
        return False
    if min(w.min(),v.min())<=1e-10 or np.min(cKDTree(x).query(x,k=2)[0][:,1])<1e-7:
        return False
    res=gs.atlas.moment_residual(dom,q,x,w)
    lo=gs.atlas.moment_residual(dom,q-2,y,v)
    defect=gs.atlas.moment_residual(dom,q-1,y,v)
    if max(res,lo)>gs.atlas.RES_TOL or defect<=gs.atlas.RES_TOL:
        return False
    rid=f'CA-E{d}-{q:02d}-{len(x)}-PI-SEMB'
    rec=dict(id=rid,family='symmetric_embedded',domain=dom,dimension=d,degree=q,points=len(x),quality='PI',nodes=x.tolist(),weights=w.tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Joint positive B_d signed-permutation orbit Hermite fit with independently weighted lower support on complete shared orbits.',reproduce=dict(script='code/gaussian_symmetric_embedded_joint.py',seed=seed,command=cmd),embedding=dict(degree=q-2,points=len(y),status='found',quality='PI',weights=sorted([[int(i),float(m)] for i,m in zip(indices,v)])))
    errs=validate(rec)
    if errs or not is_symmetric_embedded(rec):
        print('REJECT',errs,flush=True)
        return False
    write_rule(out/(rid+'.json'),rec)
    print('FOUND',rid,'K',len(y),'res',res,lo,'defect',defect, 'minw',min(w.min(),v.min()),flush=True)
    return True


def search(d,q,cap,seconds,seed,out):
    cmd=shlex.join(['python','code/gaussian_symmetric_embedded_joint.py','--dim',str(d),'--degree',str(q),'--cap',str(cap),'--seconds',str(seconds),'--seed',str(seed),'--out','results'])
    out.mkdir(parents=True,exist_ok=True)
    if q==3:
        if cap < 1+2*d:
            return False
        lay=[(),(1,)]
        u=np.array([.5,math.sqrt(d),.5])
        return record(d,q,lay,u,[0],np.array([1.]),seed,cmd,out)
    if q==5:
        if cap < 1+2*d+2**d:
            return False
        lay=[(),(1,),(d,)]
        t=.4 if d==4 else .5
        a,b=1/t,1/(2-2*t)
        m1=d/2*t*t;m2=.25*(2-2*t)**2
        u=np.array([1-m1-m2,math.sqrt(a),m1,math.sqrt(b),m2])
        return record(d,q,lay,u,[0,1],np.array([1-d/(2*a),math.sqrt(a),d/(2*a)]),seed,cmd,out)
    rng=np.random.default_rng(seed)
    end=time.monotonic()+seconds
    high_eq=gs.equations(d,q);low_eq=gs.equations(d,q-2)
    need=len(high_eq)
    layouts=list(gs.layouts(d,cap,need,2*d,min(end,time.monotonic()+5),q))
    cases=[]
    for lay in layouts:
        n=gs.layout_points(d,lay)
        if len(lay)>10:continue
        sizes=[gs.orbit_size(d,p) for p in lay]
        nu=sum(len(p)+1 for p in lay)
        for k in range(2,len(lay)):
            for sub in itertools.combinations(range(len(lay)),k):
                if nu+k<need+len(low_eq) or max(sum(lay[j]) for j in sub)<(q-2)//2:continue
                l=sum(sizes[j] for j in sub)
                if l>=n or l<math.comb(d+(q-2)//2,d):continue
                cases.append((n,l,lay,sub))
    cases.sort(key=lambda c:(c[0],c[1]))
    print('layouts',len(layouts),'cases',len(cases),flush=True)
    best=cap+1
    for attempt in range(4):
        for n,k,lay,sub in cases:
            if time.monotonic()>end:return
            if n>=best:continue
            co,st=gs.parameters(lay,d)
            low=[lay[j] for j in sub];cl,sl=gs.parameters(low,d)
            ids=[];nu=sum(len(p)+1 for p in lay)
            for i,j in enumerate(sub):
                ids.extend(range(st[j],st[j]+len(lay[j])))
                ids.append(nu+i)
            ids=np.array(ids,dtype=int)
            z=np.r_[gs.random_start(lay,d,q,rng),np.ones(len(sub))/len(sub)]
            deadline=min(time.monotonic()+.8,end)
            cache=None
            def eval(z):
                nonlocal cache
                if time.monotonic()>deadline:raise TimeoutError
                if cache is None or not np.array_equal(cache[0],z):
                    a,A=gs.invariant_system(z[:nu],co,st,high_eq,q)
                    b,B=gs.invariant_system(z[ids],cl,sl,low_eq,q-2)
                    J=np.zeros((len(a)+len(b),len(z)));J[:len(a),:nu]=A;J[len(a):,ids]=B
                    cache=(z.copy(),np.r_[a,b],J)
                return cache[1:]
            try:
                sol=least_squares(lambda z:eval(z)[0],z,jac=lambda z:eval(z)[1],bounds=(1e-10,np.inf),x_scale='jac',max_nfev=220,ftol=1e-13,gtol=1e-13,xtol=1e-13)
            except TimeoutError:continue
            r=np.max(abs(sol.fun))
            print(n,k,lay,sub,attempt,r,flush=True)
            if r<1e-12 and record(d,q,lay,sol.x[:nu],sub,sol.x[ids],seed,cmd,out):best=n


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dim',type=int,choices=[3,4],required=True)
    p.add_argument('--degree',type=int,choices=[3,5,7],required=True)
    p.add_argument('--cap',type=int,default=80)
    p.add_argument('--seconds',type=int,default=90)
    p.add_argument('--seed',type=int,default=3301)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    search(a.dim,a.degree,a.cap,a.seconds,a.seed,a.out)
