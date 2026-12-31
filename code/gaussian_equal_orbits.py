"""Fixed-weight signed-permutation Gaussian cubature search."""
import argparse,time,shlex
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from gaussian_symmetric_search import (orbit_size, layout_points, parameters, equations,
    invariant_system, layouts, expand, random_start, DOMAINS)
from gaussian_search import validated, atlas, write_rule

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--domain',choices=DOMAINS,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--min-n',type=int,required=True)
    p.add_argument('--max-n',type=int,required=True)
    p.add_argument('--seed',type=int,default=5)
    p.add_argument('--seconds',type=int,default=90)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d,q=DOMAINS[a.domain],a.degree
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    eq=equations(d,q)
    a.out.mkdir(parents=True,exist_ok=True)
    for n in range(a.min_n,a.max_n+1):
        for lay in layouts(d,n,len(eq)-1,n,min(end,time.monotonic()+.2),q):
            if time.monotonic()>end:return
            if sum(map(len,lay))<len(eq)-1:continue
            co,st=parameters(lay,d)
            inds=np.array([i for o,p in enumerate(lay) for i in range(st[o],st[o]+len(p))],int)
            masses=np.array([st[o]+len(p) for o,p in enumerate(lay)],int)
            z=random_start(lay,d,q,rng)
            z[masses]=np.array([orbit_size(d,p)/n for p in lay])
            def f(x,jac=False):
                z[inds]=x
                r,J=invariant_system(z,co,st,eq,q)
                return J[1:,inds] if jac else r[1:]
            r=least_squares(f,z[inds],jac=lambda x:f(x,True),bounds=(0,np.inf),max_nfev=100,gtol=1e-12,ftol=1e-12,xtol=1e-12)
            v=np.max(np.abs(r.fun))
            print(n,lay,v,flush=True)
            if v>1e-11:continue
            z[inds]=r.x
            x,w=expand(lay,d,z)
            w=np.full(len(x),1/n)
            residual=validated(a.domain,q,x,w,'PI','equal_weights')
            if residual is None:continue
            name=f'CA-E{d}-{q:02d}-{n}-PI-EQW'
            command=shlex.join(['python','code/gaussian_equal_orbits.py','--domain',a.domain,'--degree',str(q),'--min-n',str(a.min_n),'--max-n',str(a.max_n),'--seed',str(a.seed),'--seconds',str(a.seconds),'--out','results'])
            rec=dict(id=name,family='equal_weights',domain=a.domain,degree=q,dimension=d,points=n,quality='PI',nodes=x.tolist(),weights=(w*atlas.VOL[a.domain]).tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Fixed mass fully signed-permutation invariant Hermite orbit fitting.',reproduce=dict(script='code/gaussian_equal_orbits.py',seed=a.seed,command=command))
            write_rule(a.out/(name+'.json'),rec)
            print('FOUND',name,residual,flush=True)
            return
if __name__=='__main__':main()
