"""Polish a positive signed-permutation Gaussian rule without changing its layout."""
import argparse
import shlex
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.linalg import lstsq
from gaussian_symmetric_search import (DOMAINS, FAMILY, equations, parameters, invariant_system, orbit_size, valid, atlas_symmetry)
from gaussian_equal_row_newton import replay_seeds
from rule_io import load_rule, write_rule

def exact_layout(rule,d):
    """Use rounded groups only to classify orbits, retaining full coordinates."""
    table={}
    for p,w in zip(rule['nodes'],rule['weights']):
        x=np.sort(np.abs(p))
        k=tuple(np.round(x,11))
        if k not in table:
            table[k]=[x.copy(),[]]
        table[k][1].append(w)
    lay=[]
    chunks=[]
    for k,(x,masses) in table.items():
        groups=sorted(Counter(float(a) for a in k if a>1e-10).items())
        typ=tuple(n for _,n in groups)
        if len(masses)!=orbit_size(d,typ):
            raise ValueError('orbit mismatch')
        a=np.array([np.mean(x[np.round(x,11)==v]) for v,_ in groups])
        lay.append(typ)
        chunks.append(np.r_[np.diff(np.r_[0.,a]),sum(masses)/np.pi**(d/2)])
    return lay,np.concatenate(chunks)

def polish(lay,u,d,q,eq):
    coords,starts=parameters(lay,d)
    r,J=invariant_system(u,coords,starts,eq,q)
    print('initial',np.max(np.abs(r)),flush=True)
    for _ in range(35):
        # Equilibrate columns to protect tiny positive orbit masses from a
        # coordinate correction, then use an overdetermined least-squares solve.
        scales=np.maximum(np.linalg.norm(J,axis=0),1e-20)
        A=J/scales
        row=np.maximum(np.linalg.norm(A,axis=1),1e-20)
        v=lstsq(A/row[:,None],-r/row,cond=1e-14,lapack_driver='gelsd')[0]/scales
        alpha=min(1.,.5*np.min(-u[v<0]/v[v<0])) if np.any(v<0) else 1.
        for i in range(14):
            t=u+alpha*v
            rr,JJ=invariant_system(t,coords,starts,eq,q)
            if np.linalg.norm(rr)<np.linalg.norm(r):
                u,r,J=t,rr,JJ
                print('step',np.max(np.abs(r)),alpha,flush=True)
                break
            alpha*=.5
        else:
            break
        if np.max(np.abs(r))<4e-16:
            break
    return u

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    src=load_rule(a.source)
    dom,q=src['domain'],src['degree']
    d=DOMAINS[dom]
    lay,u=exact_layout(src,d)
    u=polish(lay,u,d,q,equations(d,q))
    r=valid(dom,q,lay,u)
    if r is None:
        return
    x,w=r
    old=src['reproduce']
    rec=dict(src,nodes=x.tolist(),weights=w.tolist(),status='proposed',method='Equilibrated invariant Hermite SVD Newton polishing. '+src['method'],reproduce=dict(script='code/gaussian_symmetric_polish.py',seed=replay_seeds(old['seed'],None),command=old['command']+' && '+shlex.join(['python','code/gaussian_symmetric_polish.py','--source',str(a.source),'--out',str(a.out)])))
    if atlas_symmetry.best_symmetric_rule(rec):
        a.out.mkdir(parents=True,exist_ok=True)
        write_rule(a.out/(src['id']+'.json'),rec)
if __name__=='__main__':
    main()
