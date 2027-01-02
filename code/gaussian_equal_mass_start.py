"""Equal-weight Gaussian fit from a rounded positive weighted rule."""
import argparse
import time
from pathlib import Path
import numpy as np
from gaussian_search import System, atlas, validated, load_rule, write_rule

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--counts',nargs='+',type=int,required=True)
    p.add_argument('--seconds',type=int,default=10)
    p.add_argument('--seed',type=int,default=1052)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    src=load_rule(a.source)
    dom=src['domain']; d=src['dimension']; q=a.degree
    rng=np.random.default_rng(a.seed)
    x0=np.asarray(src['nodes']); w0=np.asarray(src['weights'])/atlas.VOL[dom]
    keep=set(); x=[]; w=[]
    for i in range(len(x0)):
        if i in keep:continue
        j=int(np.argmin(np.linalg.norm(x0+x0[i],axis=1)))
        if j==i or j in keep:continue
        keep.update((i,j))
        x.append((x0[i]-x0[j])/2);w.append(w0[i]+w0[j])
    x=np.array(x);w=np.array(w);w/=w.sum()
    for N in a.counts:
        deadline=time.monotonic()+a.seconds
        best=float('inf')
        while time.monotonic()<deadline:
            k=N//2
            c=np.maximum(1,np.round(k*w+rng.uniform(-.6,.6,len(w))).astype(int))
            while c.sum()>k:
                j=np.argmax(c-k*w)
                if c[j]<=1:break
                c[j]-=1
            while c.sum()<k:
                c[np.argmax(k*w-c)]+=1
            if c.sum()!=k:continue
            u=np.repeat(x,c,axis=0)+rng.normal(0,.15,(k,d))
            s=System(d,q,N,True,'equal_weights',deadline=min(deadline,time.monotonic()+4))
            z,r=s.fit(u,s.mult/N)
            best=min(best,r);print(N,r,flush=True)
            X,W=s.expand(z)
            if r>1e-11:continue
            residual=validated(dom,q,X,W,'PI','equal_weights')
            if residual is None:continue
            rid=f'CA-E{d}-{q:02d}-{N}-PI-EQW'
            old=src.get('reproduce',{})
            cmd=f'python code/gaussian_equal_mass_start.py --source {a.source} --degree {q} --counts {" ".join(map(str,a.counts))} --seconds {a.seconds} --seed {a.seed} --out results'
            rec=dict(id=rid,family='equal_weights',domain=dom,dimension=d,degree=q,points=N,quality='PI',nodes=X.tolist(),weights=(W*atlas.VOL[dom]).tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Equal-mass rounded antipodal start with free Hermite refinement. '+src['method'],reproduce=dict(script='code/gaussian_equal_mass_start.py',seed=[old.get('seed'),a.seed] if old.get('seed') is not None else a.seed,command=old.get('command','')+' && '+cmd))
            a.out.mkdir(parents=True,exist_ok=True)
            write_rule(a.out/(rid+'.json'),rec)
            print('FOUND',rid,residual,flush=True)
            break
        print('BEST',N,best,flush=True)
if __name__=='__main__':main()
