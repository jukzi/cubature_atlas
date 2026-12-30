"""Release cyclic symmetry to antipodal pairs and delete further pairs."""
import argparse,sys,time,math,itertools
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, solve_triangular, lstsq
from scipy.spatial.distance import pdist,cdist
from equal_recover_4d import polys,exps
from rule_io import load_rule,write_rule
from functools import lru_cache

@lru_cache(None)
def moment(a):
    if any(v%2 for v in a): return 0.
    h=[v//2 for v in a]
    return 2*math.prod(math.factorial(v)/math.factorial(v//2)/4**(v//2) for v in a)/math.factorial(sum(h)+2)

def run(a):
    data=load_rule(a.source); X=np.asarray(data['nodes']); q=data['degree']; rng=np.random.default_rng(a.seed)
    rep=X.reshape(-1,a.group,4)[:,:a.group//2].reshape(-1,4).copy()
    e=exps(q); e=e[(e.sum(axis=1)%2)==0]
    G=np.array([[moment(tuple(v)) for v in (row+e)] for row in e])
    m=np.array([moment(tuple(row)) for row in e]);wh=solve_triangular(cholesky(G,lower=True),np.eye(len(G)),lower=True)[1:]
    def fun(x,jac=False):
        f,j=polys(x,e)
        r=wh@(f.mean(1)-m)
        if jac:return r,wh@j.reshape(len(e),-1)/len(x)
        return r
    end=time.monotonic()+a.seconds
    while len(rep)>a.minimum//2:
        D=np.minimum(cdist(rep,rep),cdist(rep,-rep));np.fill_diagonal(D,np.inf)
        ids=list(dict.fromkeys([*np.argsort(D.min(1))[:8],*rng.permutation(len(rep))[:8]]))
        found=False
        for ix in ids:
            x=np.delete(rep,ix,axis=0)
            for it in range(60):
                if time.monotonic()>end:return
                r,j=fun(x,True); norm=np.linalg.norm(r)
                if norm<1e-12:break
                step=lstsq(j,-r,cond=1e-10,lapack_driver='gelsy')[0].reshape(x.shape)
                step*=min(1.,.4/max(1e-15,np.linalg.norm(step,axis=1).max()))
                for scale in (1.,.5,.25,.125,.0625,.03125,.015625):
                    y=x+scale*step;y/=np.maximum(1,np.linalg.norm(y,axis=1)[:,None]/.9999)
                    if np.linalg.norm(fun(y))<norm:x=y;break
                else:break
            err=np.linalg.norm(fun(x));print(2*len(x),ix,err,flush=True)
            if err<1e-11:
                pts=np.vstack([x,-x])
                if pdist(pts).min()<1e-6:continue
                N=len(pts);ident=f'CA-B4-{q:02d}-{N}-PI-EQW';script='code/hyperball_cyclic_pair_reduce.py'
                record=dict(id=ident,domain='hyperball',family='equal_weights',dimension=4,degree=q,points=N,quality='PI',origin='found',status='proposed',symmetry='g2',method='Release cyclic rotations to antipodal pairs and remove pairs by minimum-norm Newton. '+data['method'],reproduce=dict(script=script,seed=a.seed,command=data['reproduce']['command']+f' && python {script} --source results/{data["id"]}.json --group {a.group} --minimum {a.minimum} --seed {a.seed} --seconds {a.seconds} --out results'),nodes=pts.tolist(),weights=[np.pi**2/(2*N)]*N)
                write_rule(a.out/(ident+'.json'),record);print('FOUND',ident,flush=True);rep=x;found=True;break
        if not found:break

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--group',type=int,default=10);p.add_argument('--minimum',type=int,default=294);p.add_argument('--seed',type=int,default=334);p.add_argument('--seconds',type=int,default=80);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);run(a)
