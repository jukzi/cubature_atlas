"""Warm antipodal and free-node theoretical-weight refinement on the cylinder."""
import argparse, time
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform
import gap_search as g
from rule_io import load_rule, write_rule
import build_atlas as a

def pairs(X):
    ii=np.flatnonzero([tuple(p)>tuple(-p) for p in X])
    return X[ii]

def density(X):
    d=np.sqrt((1-(X[:,:2]**2).sum(1))*(1-X[:,2]**2))
    return d*a.VOL['cylinder']/d.sum()

def arrange(P,central):
    return np.vstack((P,-P)) if central else P

def save(X,W,q,seed,source,out,start,seconds):
    N=len(X);rid=f'CA-Y3-{q:02d}-{N}-PI-TW'
    assert a.moment_residual('cylinder',q,X,W)<a.RES_TOL and a.theoretical_weight_deviation('cylinder',X,W)<a.THEO_WEIGHT_TOL
    assert a.margin('cylinder',X)>1e-7 and pdist(X).min()>1e-5
    rr=dict(id=rid,family='theoretical_weights',domain='cylinder',dimension=3,degree=q,points=N,quality='PI',origin='found',author='OpenAI Codex (AI-assisted)',status='proposed',nodes=X.tolist(),weights=W.tolist(),method='Antipodal warm continuation and orbit deletion in normalized boundary-density moments; density sqrt((1-r^2)(1-z^2)).',reproduce=dict(script='code/cylinder_tw_warm.py',seed=seed,command=f'python code/cylinder_tw_warm.py --degree {q} --seed {seed} --source {source} --start {start} --seconds {seconds} --out results'))
    write_rule(out/(rid+'.json'),rr)
    print('ACCEPT',rid,'res',a.moment_residual('cylinder',q,X,W),'tw',a.theoretical_weight_deviation('cylinder',X,W),'margin',a.margin('cylinder',X),'sep',pdist(X).min(),flush=True)
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--degree',type=int,required=True);ap.add_argument('--seed',type=int,default=1825);ap.add_argument('--seconds',type=int,default=120);ap.add_argument('--source',required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--start',type=int,default=0);opt=ap.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True);end=time.monotonic()+opt.seconds;rng=np.random.default_rng(opt.seed);P=pairs(np.array(load_rule(opt.source)['nodes']))
    if opt.start and opt.start//2>len(P):
        n=opt.start//2-len(P);t=rng.uniform(0,2*np.pi,n);rad=np.sqrt(rng.uniform(0.01,.92,n));z=rng.uniform(-.95,.95,n)
        P=np.vstack((P,np.c_[rad*np.cos(t),rad*np.sin(t),z]))
    X=arrange(P,True);base=g.search('cylinder',opt.degree,'TW',[len(X)],opt.seed,1,None,central=True,starts=[(X,density(X))],deadline=min(end,time.monotonic()+35))
    if base is None:return
    X,W=base;save(X,W,opt.degree,opt.seed,opt.source,opt.out,opt.start,opt.seconds);P=pairs(X)
    while time.monotonic()<end:
        D=squareform(pdist(P));np.fill_diagonal(D,np.inf)
        ds=np.linalg.norm(P[:,None,:]+P[None,:,:],axis=2);np.fill_diagonal(ds,np.inf);D=np.minimum(D,ds)
        ranking=np.argsort(density(P)*D.min(1))
        ok=False
        for i in ranking[:10]:
            Y=arrange(np.delete(P,i,axis=0),True)
            hit=g.search('cylinder',opt.degree,'TW',[len(Y)],opt.seed,1,None,central=True,starts=[(Y,density(Y))],deadline=min(end,time.monotonic()+8))
            if hit is None:continue
            X,W=hit
            if a.margin('cylinder',X)<=1e-7:continue
            save(X,W,opt.degree,opt.seed,opt.source,opt.out,opt.start,opt.seconds);P=pairs(X);ok=True;break
        if not ok:break
if __name__=='__main__':main()
