"""Warm Gaussian equal-weight deletion with exact-size Hermite Newton polish."""
import argparse,time,shlex
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from gaussian_search import System, atlas, validated, load_rule, write_rule

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    src=load_rule(a.source)
    dom,q,d,n=src['domain'],src['degree'],src['dimension'],src['points']
    x=np.asarray(src['nodes'])
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    first=True
    tried=0
    best=float('inf')
    while time.monotonic()<end:
        N=n if first else n-1
        trial=x.copy()
        if not first:
            # Try various candidates, not just the first node among tied masses.
            dist=cKDTree(x).query(x,k=2)[0][:,1]
            ids=np.argsort(dist)[:min(30,n)]
            i=int(rng.choice(ids if tried%2==0 else np.arange(n)))
            trial=np.delete(trial,i,axis=0)
        first=False
        s=System(d,q,N,False,'equal_weights',deadline=min(end,time.monotonic()+5))
        w=np.full(N,1/N)
        if N==n:
            z=s.pack(trial,w)
            nr=np.max(np.abs(s.evaluate(z)))
        else:
            z,nr=s.fit(trial,w)
            tried+=1
        best=min(best,nr)
        print(N,nr,flush=True)
        if nr>1e-10:continue
        polish=System(d,q,N,False,'equal_weights')
        for _ in range(10):
            f=polish.evaluate(z)
            delta=np.linalg.lstsq(polish.evaluate(z,True),-f,rcond=1e-12)[0]
            if max(abs(polish.evaluate(z+delta)))>=max(abs(f)):break
            z+=delta
        X,W=polish.expand(z)
        sep=cKDTree(X).query(X,k=2)[0][:,1].min()
        res=validated(dom,q,X,W,'PI','equal_weights')
        if res is None or max(abs(polish.evaluate(z)))>1e-12 or sep<1e-6:continue
        rid=f'CA-E{d}-{q:02d}-{N}-PI-EQW'
        old=src['reproduce']
        cmd=shlex.join(['python','code/gaussian_equal_delete_polish.py','--source',str(a.source),'--seconds',str(a.seconds),'--seed',str(a.seed),'--out','results'])
        rec=dict(id=rid,family='equal_weights',domain=dom,dimension=d,degree=q,points=N,quality='PI',nodes=X.tolist(),weights=(W*atlas.VOL[dom]).tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Equal-weight random node deletion and minimum-norm Hermite Newton polish. '+src['method'],reproduce=dict(script='code/gaussian_equal_delete_polish.py',seed=[old['seed'],a.seed],command=old['command']+' && '+cmd))
        a.out.mkdir(parents=True,exist_ok=True)
        write_rule(a.out/(rid+'.json'),rec)
        print('FOUND',rid,res,sep,flush=True)
        n=N
        x=X
        best=float('inf')
    print('BEST smaller',best,flush=True)
if __name__=='__main__':main()
