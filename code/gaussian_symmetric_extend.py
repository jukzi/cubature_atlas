"""Extend a compact symmetric Gaussian orbit rule to a higher degree."""
import argparse, time, shlex
from pathlib import Path
import numpy as np
import gaussian_symmetric_search as s
from rule_io import write_rule

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain',required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--from-rule',type=Path,required=True)
    p.add_argument('--cap',type=int,default=300)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=s.DOMAINS[a.domain]
    layout,u,source=s.starts_from_rule(a.from_rule,d)
    eq=s.equations(d,a.degree)
    types=[x for x in s.orbit_types(d) if x and s.orbit_size(d,x)<=96]
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    cap=a.cap
    a.out.mkdir(parents=True,exist_ok=True)
    while time.monotonic()<end:
        add=[]
        while len(u)+sum(len(x)+1 for x in add)<len(eq)+rng.integers(0,3):
            add.append(types[rng.integers(len(types))])
        if s.layout_points(d,layout+add)>cap or not add: continue
        v=s.random_start(add,d,a.degree,rng)
        _,starts=s.parameters(add,d)
        v[starts+np.array(list(map(len,add))) ]*=rng.uniform(.005,.15)
        x=np.r_[u.copy(),v]
        x=np.maximum(x*rng.lognormal(0,.1,len(x)),1e-12)
        z,norm=s.fit(layout+add,d,a.degree,eq,x,min(end,time.monotonic()+3))
        N=s.layout_points(d,layout+add)
        print(N,add,norm,flush=True)
        if z is None:continue
        r=s.valid(a.domain,a.degree,layout+add,z)
        if r is None:continue
        X,W=r
        rid=f'CA-E{d}-{a.degree:02d}-{N}-PI-MSYM'
        command=shlex.join(['python','code/gaussian_symmetric_extend.py','--domain',a.domain,'--degree',str(a.degree),'--from-rule',str(a.from_rule),'--cap',str(a.cap),'--seed',str(a.seed),'--seconds',str(a.seconds),'--out','results'])
        record=dict(id=rid,family=s.FAMILY,domain=a.domain,degree=a.degree,dimension=d,points=N,quality='PI',nodes=X.tolist(),weights=W.tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Higher-degree B4 fit by adding randomized orbit strata to a lower-degree warm source. '+source.get('method',''),reproduce=dict(script='code/gaussian_symmetric_extend.py',seed=source.get('reproduce',{}).get('seed',a.seed),command=source.get('reproduce',{}).get('command','')+' && '+command))
        if not s.atlas_symmetry.best_symmetric_rule(record):continue
        write_rule(a.out/(rid+'.json'),record)
        print('FOUND',rid,flush=True)
        cap=N-1
if __name__=='__main__':main()
