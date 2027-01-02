"""Prune a higher-degree B_d Gaussian rule through positive LP and orbit elimination."""
import argparse, shlex, time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from gaussian_symmetric_search import (DOMAINS, FAMILY, starts_from_rule, equations,
    invariant_system, parameters, layout_points, orbit_size, fit, valid,
    atlas_symmetry)
from rule_io import write_rule
from gaussian_equal_row_newton import replay_seeds

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--seconds',type=int,default=90)
    p.add_argument('--seed',type=int,default=12)
    p.add_argument('--cap',type=int,default=1000)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    from rule_io import load_rule
    src=load_rule(a.source)
    dom=src['domain']
    d=DOMAINS[dom]
    q=a.degree
    layout,u,_=starts_from_rule(a.source,d)
    eq=equations(d,q)
    coords,starts=parameters(layout,d)
    mids=np.asarray([s+len(t) for s,t in zip(starts,layout)])
    r,J=invariant_system(u,coords,starts,eq,q)
    M=J[:,mids]
    rhs=np.zeros(len(eq))
    rhs[0]=1.
    chunks=np.split(u,starts[1:])
    sizes=np.array([orbit_size(d,t) for t in layout])
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    cap=a.cap
    a.out.mkdir(parents=True,exist_ok=True)
    while time.monotonic()<end:
        obj=sizes*rng.lognormal(0,1.3,len(layout))
        lp=linprog(obj,A_eq=M,b_eq=rhs,bounds=(0,None),method='highs')
        if not lp.success:
            print('LP failure',lp.message,flush=True)
            continue
        keep=np.flatnonzero(lp.x>1e-12)
        lay=[layout[i] for i in keep]
        z=np.concatenate([np.r_[chunks[i][:-1],lp.x[i]] for i in keep])
        N=layout_points(d,lay)
        print('LP',N,len(lay),flush=True)
        for stage in range(len(lay)):
            if time.monotonic()>end:
                break
            if len(z)<len(eq):
                break
            result=valid(dom,q,lay,z)
            if result is not None and N<=cap:
                X,W=result
                rid=f'CA-E{d}-{q:02d}-{N}-PI-MSYM'
                old=src.get('reproduce', {'seed':None, 'command':'# warm source '+str(a.source)})
                cmd=shlex.join(['python','code/gaussian_symmetric_prune.py','--source',str(a.source),'--degree',str(q),'--seconds',str(a.seconds),'--seed',str(a.seed),'--cap',str(a.cap),'--out',str(a.out)])
                rec=dict(id=rid,family=FAMILY,domain=dom,dimension=d,degree=q,points=N,quality='PI',nodes=X.tolist(),weights=W.tolist(),status='proposed',origin='found',author='Cubature Atlas numerical search',method='Positive invariant Hermite LP support elimination and nonlinear orbit pruning. '+src['method'],reproduce=dict(script='code/gaussian_symmetric_prune.py',seed=replay_seeds(old['seed'],a.seed),command=(old['command']+' && ' if src.get('reproduce') else '')+cmd))
                if atlas_symmetry.best_symmetric_rule(rec):
                    write_rule(a.out/(rid+'.json'),rec)
                    cap=N-1
                    print('FOUND',rid,flush=True)
            if len(lay)<3:
                break
            cs=np.split(z,np.cumsum([len(x)+1 for x in lay])[:-1])
            order=sorted(range(len(lay)),key=lambda i: cs[i][-1]/orbit_size(d,lay[i])*rng.lognormal(0,.8))
            accepted=False
            for i in order:
                ll=lay[:i]+lay[i+1:]
                vv=np.concatenate(cs[:i]+cs[i+1:])
                if len(vv)<len(eq):
                    continue
                v,norm=fit(ll,d,q,eq,np.maximum(vv,1e-15),min(end,time.monotonic()+2))
                nn=layout_points(d,ll)
                print('delete',nn,norm,flush=True)
                if v is not None and valid(dom,q,ll,v) is not None:
                    lay,z,N=ll,v,nn
                    accepted=True
                    break
            if not accepted:
                break
if __name__=='__main__':main()
