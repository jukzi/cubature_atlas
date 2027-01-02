"""Improve minimum separation of a valid equal-weight Gaussian rule."""
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from gaussian_search import System, atlas, validated, load_rule, write_rule

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--seconds',type=int,default=20)
    p.add_argument('--seed',type=int,default=1062)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    src=load_rule(a.source)
    dom,q,d,n=src['domain'],src['degree'],src['dimension'],src['points']
    x=np.asarray(src['nodes'])
    w=np.asarray(src['weights'])/atlas.VOL[dom]
    rng=np.random.default_rng(a.seed)
    best=cKDTree(x).query(x,k=2)[0][:,1].min()
    end=time.monotonic()+a.seconds
    while time.monotonic()<end:
        trial=x+rng.normal(0,.01,x.shape)
        s=System(d,q,n,False,'equal_weights',deadline=min(end,time.monotonic()+3))
        z,r=s.fit(trial,w)
        X,W=s.expand(z)
        sep=cKDTree(X).query(X,k=2)[0][:,1].min()
        if r>1e-10 or sep<=best:continue
        residual=validated(dom,q,X,W,'PI','equal_weights')
        if residual is None:continue
        # Restore the moment equations after the separation perturbation.
        polish=System(d,q,n,False,'equal_weights')
        u=polish.pack(X,W)
        for _ in range(10):
            f=polish.evaluate(u)
            delta=np.linalg.lstsq(polish.evaluate(u,True),-f,rcond=1e-12)[0]
            if max(abs(polish.evaluate(u+delta)))>=max(abs(f)):
                break
            u+=delta
        X,W=polish.expand(u)
        sep=cKDTree(X).query(X,k=2)[0][:,1].min()
        if sep<=best or validated(dom,q,X,W,'PI','equal_weights') is None:
            continue
        best=sep
        x,w=X,W
        rec=dict(src)
        rec.pop('symmetry',None)
        rec.update(nodes=x.tolist(),weights=(w*atlas.VOL[dom]).tolist(),status='proposed',method='Equal-weight random spreading and moment refit; '+src['method'],reproduce=dict(script='code/gaussian_equal_spread.py',seed=[src['reproduce']['seed'],a.seed],command=src['reproduce']['command']+f' && python code/gaussian_equal_spread.py --source {a.source} --seconds {a.seconds} --seed {a.seed} --out results'))
        a.out.mkdir(parents=True,exist_ok=True)
        write_rule(a.out/(src['id']+'.json'),rec)
        print('FOUND',best,residual,flush=True)
if __name__=='__main__':main()
