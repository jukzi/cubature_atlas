"""Balanced removal of antipodal pairs from a higher-degree equal-weight ball rule."""
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import ball_equal_free_search as base
import build_atlas as atlas
from rule_io import load_rule, write_rule


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--counts',nargs='+',type=int,required=True)
    p.add_argument('--seed',type=int,default=944)
    p.add_argument('--seconds',type=int,default=100)
    p.add_argument('--fit-seconds',type=int,default=20)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--separation',type=float,default=.004)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    src=load_rule(args.source)
    X=np.asarray(src['nodes'])
    d,j=cKDTree(X).query(-X)
    if d.max()>1e-10:
        raise ValueError('Antipodal warm start required')
    X=X[np.arange(len(X))<j]
    rng=np.random.default_rng(args.seed)
    sys=base.System(args.degree,central=True)
    stop=time.monotonic()+args.seconds
    for target in args.counts:
        if time.monotonic()>stop:
            break
        if target>=2*len(X) or target%2:
            continue
        want=target//2
        F,_=sys.values_grad(X)
        keep=np.ones(len(X),bool)
        total=F.sum(1)
        norm=(F*F).sum(0)
        while keep.sum()>want:
            score=norm-2*(F.T@total)+.02*norm.mean()*rng.random(len(X))
            score[~keep]=np.inf
            i=int(score.argmin())
            keep[i]=False
            total-=F[:,i]
        Y,e=base.fit(sys,X[keep],min(stop,time.monotonic()+args.fit_seconds),iters=400)
        if e<1e-10:
            for iteration in range(4):
                if time.monotonic()>stop:
                    break
                Z=np.vstack([Y,-Y])
                tree=cKDTree(Z)
                nearest,index=tree.query(Y,k=2)
                if nearest[:,1].min()>=args.separation:
                    break
                D=np.zeros_like(Y)
                for a in np.flatnonzero(nearest[:,1]<args.separation):
                    i=int(index[a,1])
                    b=i%len(Y)
                    sign=1 if i<len(Y) else -1
                    delta=Y[a]-sign*Y[b]
                    length=np.linalg.norm(delta)
                    if length<1.e-10:
                        delta=rng.normal(size=3)
                        length=np.linalg.norm(delta)
                    push=.6*args.separation*delta/length
                    D[a]+=push
                    D[b]-=sign*push
                V=Y+D
                V/=np.maximum(1,np.linalg.norm(V,axis=1)/.995)[:,None]
                V,er=base.fit(sys,V,min(stop,time.monotonic()+12),iters=180)
                Vfull=np.vstack([V,-V])
                sepnew=cKDTree(Vfull).query(Vfull,k=2)[0][:,1].min()
                print('spread',iteration,sepnew,er,flush=True)
                if er<1e-10 and sepnew>nearest[:,1].min():
                    Y=V
                    e=er
        Z=np.vstack([Y,-Y])
        W=np.full(len(Z),atlas.VOL['ball']/len(Z))
        sep=cKDTree(Z).query(Z,k=2)[0][:,1].min()
        err=atlas.moment_residual('ball',args.degree,Z,W)
        margin=atlas.margin('ball',Z)
        print('result',len(Z),e,err,'sep',sep,'margin',margin,flush=True)
        if err>1e-13 or e>1e-10 or sep<1e-5 or margin<=0:
            continue
        X=Y
        rid=f'CA-B3-{args.degree:02d}-{len(Z)}-PI-EQW'
        previous=src['reproduce']
        source=f'results/{args.source.name}' if args.source.parent.name in ('work','results') else f'rules/atlas/asym/equal_weights/ball/{args.source.name}'
        script='code/ball_equal_central_reduce.py'
        command=previous['command']+f' && python {script} --source {source} --degree {args.degree} --counts '+' '.join(map(str,args.counts))+f' --seed {args.seed} --seconds {args.seconds} --fit-seconds {args.fit_seconds} --separation {args.separation} --out results'
        record=dict(id=rid,domain='ball',family='equal_weights',dimension=3,degree=args.degree,points=len(Z),quality='PI',origin='found',status='proposed',author='Cubature Atlas numerical search',method='Warm antipodal pair deletion from higher degree, moment-balanced greedy selection, antipodal pair spreading and mapped Cartesian Gegenbauer Newton; '+src['method'],reproduce=dict(script=script,seed=previous.get('seed',args.seed),command=command),nodes=Z.tolist(),weights=W.tolist())
        write_rule(args.out/(rid+'.json'),record)


if __name__=='__main__':
    main()
