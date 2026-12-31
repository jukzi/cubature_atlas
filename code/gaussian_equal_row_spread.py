"""Perturb close nodes and restore Gaussian equal-weight moments by row Newton."""
import argparse, shlex, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from gaussian_search import System, atlas, validated, load_rule, write_rule
from gaussian_equal_row_newton import fit, replay_seeds

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--seed',type=int,default=142)
    p.add_argument('--seconds',type=int,default=30)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    src=load_rule(a.source)
    dom,q,d,n=src['domain'],src['degree'],src['dimension'],src['points']
    x=np.asarray(src['nodes'])
    w=np.full(n,1/n)
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    s=System(d,q,n,False,'equal_weights')
    best=cKDTree(x).query(x,k=2)[0][:,1].min()
    print('initial',best,flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    while time.monotonic()<end:
        dist=cKDTree(x).query(x,k=2)[0][:,1]
        scale=np.clip(.03-dist,0,.03)
        trial=x+rng.normal(0,1,x.shape)*scale[:,None]*rng.uniform(.25,1.5)
        X,r=fit(s,trial,min(end,time.monotonic()+8))
        sep=cKDTree(X).query(X,k=2)[0][:,1].min()
        if r>5e-13 or sep<=best or validated(dom,q,X,w,'PI','equal_weights') is None:
            continue
        best=sep
        x=X
        rec=dict(src)
        rec.pop('symmetry',None)
        rec.update(nodes=x.tolist(),weights=(w*atlas.VOL[dom]).tolist(),status='proposed',method='Close-pair spreading with equal-weight moment-space Newton refit. '+src['method'],reproduce=dict(script='code/gaussian_equal_row_spread.py',seed=replay_seeds(src['reproduce']['seed'],a.seed),command=src['reproduce']['command']+' && '+shlex.join(['python','code/gaussian_equal_row_spread.py','--source',str(a.source),'--seconds',str(a.seconds),'--seed',str(a.seed),'--out',str(a.out)])))
        write_rule(a.out/(src['id']+'.json'),rec)
        print('FOUND',best,r,flush=True)
if __name__=='__main__':main()
