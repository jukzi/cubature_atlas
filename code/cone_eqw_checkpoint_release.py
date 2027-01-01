"""Continue a saved compact C3 cone fit, releasing the artificial wall floor."""
import argparse, math, shlex, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import cho_factor, cho_solve
from cone_eqw_cyclic_compact import evaluate_weighted
from cone_equal_mixed import expand
from cone_eqw_gap import project
from round_volume_warm import modes, verify
from rule_io import load_rule, write_rule

def fit(p,degree,ax,seconds,margin=1e-6):
    mode=modes(degree,'none')[1:]
    mode=mode[mode[:,0]%3==0]
    counts=np.r_[np.full(len(p)-ax,3),np.ones(ax,dtype=int)]
    cols=np.array([i for i in range(3*len(p)) if i//3<len(p)-ax or i%3==2])
    p=project(p.copy(),margin)
    p[-ax:,:2]=0
    end=time.monotonic()+seconds
    R,J=evaluate_weighted(p,degree,mode,True,counts)
    J=J[:,cols]
    err=np.linalg.norm(R)
    lam=1e-12
    for it in range(10000):
        if time.monotonic()>=end or err<8e-14:break
        H=J@J.T
        diag=max(np.mean(np.diag(H)),1e-12)
        for _ in range(14):
            try:
                delta=J.T@cho_solve(cho_factor(H+lam*diag*np.eye(len(R))),R)
            except np.linalg.LinAlgError:
                lam*=5
                continue
            step=np.zeros(p.size)
            step[cols]=delta
            u=project(p-step.reshape(p.shape),margin)
            T,_=evaluate_weighted(u,degree,mode,False,counts)
            et=np.linalg.norm(T)
            if et<err:
                p,R,err=u,T,et
                lam=max(lam*.3,1e-14)
                break
            lam*=4
        else:break
        R,J=evaluate_weighted(p,degree,mode,True,counts)
        J=J[:,cols]
        if it%100==99:print('step',it,err,flush=True)
    return p,err

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--source',required=True)
    parser.add_argument('--degree',type=int,required=True)
    parser.add_argument('--seconds',type=int,default=60)
    parser.add_argument('--seed',type=int,default=2501)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    src=load_rule(a.source)
    data=np.load(a.checkpoint)
    P,ax=data['p'],int(data['ax'])
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    a.out.mkdir(parents=True,exist_ok=True)
    def save(p,err):
        X=expand(p,3,ax)
        W=np.full(len(X),math.pi/3/len(X))
        ok,mono,margin=verify('cone',a.degree,X,W)
        sep=cKDTree(X).query(X,k=2)[0][:,1].min()
        if not(ok and mono<1e-13 and sep>1e-5 and margin>1e-7):
            print('stock reject',len(X),err,mono,margin,sep,flush=True)
            return False
        rid=f'CA-K3-{a.degree:02d}-{len(X)}-PI-EQW'
        old=src.get('reproduce',{})
        chain=old.get('command','')
        cmd='python code/cone_eqw_cyclic_compact.py --degree 18 --source '+a.source+' --seed 2501 --add-orbits 300 --seconds 115 --lift-seconds 90 --fit-seconds 12 --batch 8 --max-iterations 10000 --min-damping 1e-14 --checkpoint '+str(a.checkpoint)+' --out '+str(a.out)+' && python code/cone_eqw_checkpoint_release.py '+shlex.join(sys.argv[1:])
        rec=dict(id=rid,domain='cone',dimension=3,degree=a.degree,points=len(X),family='equal_weights',quality='PI',origin='found',status='proposed',author='ChatGPT (AI-assisted)',method='Warm cyclic cone equal-mass orbit continuation, released projection floor, and orbit deletion. '+src.get('method',''),reproduce=dict(script='code/cone_eqw_checkpoint_release.py',seed=old.get('seed') if old.get('seed') is not None else a.seed,command=chain+' && '+cmd if chain else cmd),nodes=X.tolist(),weights=W.tolist())
        write_rule(a.out/(rid+'.json'),rec)
        print('ACCEPT',rid,err,mono,margin,sep,flush=True)
        return True
    P,e=fit(P,a.degree,ax,min(30,end-time.monotonic()))
    print('release',e,flush=True)
    if e>1e-12 or not save(P,e):return
    for batch in (4,2,1):
        while time.monotonic()<end:
            sep=cKDTree(P[:-ax]).query(P[:-ax],k=2)[0][:,1]
            for order in (np.argsort(sep),rng.permutation(len(P)-ax)):
                if time.monotonic()>=end:return
                Q,e=fit(np.delete(P,order[:batch],axis=0),a.degree,ax,min(12,end-time.monotonic()))
                print('delete',len(expand(Q,3,ax)),e,flush=True)
                if e<1e-12 and save(Q,e):P=Q;break
            else:break
if __name__=='__main__':main()
