"""Refit a horizontal-ring cylinder candidate, retaining ring regularity."""
import argparse
import ast
import re
import shlex
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from cylinder_equal_rings import fit,expand
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule
from rule_io import load_rule,write_rule

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=2804)
    parser.add_argument('--seconds',type=int,default=20)
    args=parser.parse_args()
    src=load_rule(args.source)
    q=src['degree']
    W0=np.asarray(src['weights'])
    pts0=np.asarray(src['nodes'])
    m=re.search(r'orders (\[[^]]+\]), midplane (\[[^]]+\])',src['method'])
    ct=np.array(ast.literal_eval(m[1]))
    mid=np.array(ast.literal_eval(m[2]))
    pos=0
    X=[]
    ph=[]
    for order,plane in zip(ct,mid):
        x,y,z=pts0[pos]
        X.append([np.hypot(x,y),z])
        ph.append(round(np.arctan2(y,x)*order/np.pi)*np.pi/order if order>1 else 0.)
        pos+=order*(1 if plane else 2)
    X=np.asarray(X)
    ph=np.asarray(ph)
    rng=np.random.default_rng(args.seed)
    end=time.monotonic()+args.seconds
    best=cKDTree(pts0).query(pts0,k=2)[0][:,1].min()
    best_n=len(pts0)
    args.out.mkdir(exist_ok=True,parents=True)
    while time.monotonic()<end:
        P=X.copy()
        O=ct.copy()
        H=mid.copy()
        A=ph.copy()
        if rng.random()<.5:
            i=rng.integers(len(O))
            if not H[i] and rng.random()<.3:
                H[i]=True
                P[i,1]=0
            else:
                P,O,H,A=np.delete(P,i,0),np.delete(O,i),np.delete(H,i),np.delete(A,i)
            if np.sum((O==1)&H)>1:
                continue
        else:
            P[O>1,0]+=rng.normal(0,.01,(O>1).sum())
            P[~H,1]+=rng.normal(0,.01,(~H).sum())
        Y,e=fit(q,O,H,A,rng,min(end,time.monotonic()+2),P)
        if Y is None or e>1e-11:
            continue
        pts=expand(Y,O,H,A)
        N=len(pts)
        W=np.full(N,2*np.pi/N)
        ok,mono,margin=verify('cylinder',q,pts,W)
        sep=cKDTree(pts).query(pts,k=2)[0][:,1].min()
        if not(ok and mono<1e-13 and sep>1e-5 and margin>1e-7 and (N<best_n or N==best_n and sep>best)):
            continue
        rid=f'CA-Y3-{q:02d}-{N}-PI-EQW'
        r=dict(src,id=rid,points=N,nodes=pts.tolist(),weights=W.tolist(),method=f"Regular ring spacing and orbit-removal refit, orders {O.tolist()}, midplane {H.tolist()}; "+src['method'],reproduce=dict(script='code/cylinder_ring_polish.py',seed=src['reproduce']['seed'],command=src['reproduce']['command']+' && python code/cylinder_ring_polish.py '+shlex.join(sys.argv[1:])))
        if not best_symmetric_rule(r):
            continue
        r.pop('_symkey',None)
        write_rule(args.out/(rid+'.json'),r)
        print('accepted',rid,e,mono,margin,sep,flush=True)
        best_n=N
        best=sep
        X,ct,mid,ph=Y,O,H,A
if __name__=='__main__':
    main()
