"""Warm thinning of near-antipodal fixed weight ball rules."""
import argparse
import os
import time
import shlex
from pathlib import Path
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np
from scipy.spatial import cKDTree
from ball_equal_free_search import System, fit, good, fixed_weights, load_rule, write_rule
from search_memory import dense_element_budget

def thin(X,N,degree,mode,seed):
    """Select a moment-balanced subset of antipodal pairs."""
    rng=np.random.default_rng(seed)
    F,_=System(degree,central=True).values_grad(X)
    keep=np.ones(len(X),bool)
    total=F.sum(1)
    # Choose deletion that leaves a small normalized polynomial residual;
    # shortest distances select among near-equivalent pairs.
    NN=cKDTree(np.r_[X,-X]).query(X,k=2)[0][:,1]
    near=NN/NN.max()
    norm=(F*F).sum(0)
    while np.count_nonzero(keep)>N:
        g=norm-2*(total@F)
        if mode=='balanced':
            score=g + .04*np.mean(norm)*near
        elif mode=='close':
            score=g+.35*np.mean(norm)*near
        elif mode=='nearest':
            score=near.copy()
        else:
            score=g+.1*np.mean(norm)*rng.random(len(X))
        score[~keep]=np.inf
        i=int(np.argmin(score))
        keep[i]=False
        total-=F[:,i]
    print('thinning',len(X)*2,'->',N*2,mode,'initial norm',np.linalg.norm(total)/N,flush=True)
    return X[keep]

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--from-rule',type=Path,required=True)
    a.add_argument('--degree',type=int,default=17)
    a.add_argument('--points',type=int,nargs='+',default=[780,840,860])
    a.add_argument('--mode',choices=('balanced','close','random','nearest'),default='balanced')
    a.add_argument('--seconds',type=float,default=110)
    a.add_argument('--seed',type=int,default=201)
    a.add_argument('--max-removals',type=int,default=8)
    a.add_argument('--step',type=int,default=2)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    if (args.degree < 3 or args.seconds <= 0 or args.max_removals < 0
            or args.step < 2 or args.step % 2 or any(n < 2 or n % 2 for n in args.points)):
        a.error('positive budget and even point counts required')
    src=load_rule(args.from_rule)
    if src.get('domain') != 'ball' or src.get('quality') != 'PI':
        a.error('expected an equal-weight PI ball rule')
    X=np.asarray(src['nodes'])
    if len(X)%2 or np.max(np.linalg.norm(X[:len(X)//2]+X[len(X)//2:],axis=1))>1e-3:
        raise ValueError('source must store approximately paired halves')
    if len(set(src['weights'])) != 1 or src['degree'] < args.degree:
        a.error('source must have exactly equal weights and sufficient degree')
    X=(X[:len(X)//2]-X[len(X)//2:])/2
    sys=System(args.degree,central=True)
    if len(sys.rows)*3*len(X) > dense_element_budget(copies=5):
        a.error('dense system exceeds available RAM budget')
    deadline=time.monotonic()+args.seconds
    args.out.mkdir(exist_ok=True,parents=True)
    best=len(X)*2
    B=X
    def save(Q,history):
        nonlocal best,B
        P=np.r_[Q,-Q]
        if not good(P,args.degree):
            return False
        # Exact antipodal P is itself a valid fixed-weight rule. A full-polish
        # may be attempted separately; don't perturb exact moments needlessly.
        N=len(P)
        command = shlex.join([
            "python", "code/ball_equal_warm_thin.py", "--from-rule", str(args.from_rule),
            "--degree", str(args.degree), "--points", *map(str, args.points),
            "--mode", args.mode, "--seed", str(args.seed), "--seconds", str(args.seconds),
            "--max-removals", str(args.max_removals), "--step", str(args.step), "--out", str(args.out)
        ])
        previous = src.get("reproduce", {})
        seed = previous.get("seed")
        seeds = ([seed] if isinstance(seed, int) else seed or []) + [args.seed]
        if previous.get("command"):
            command = previous["command"] + " && " + command
        rid = f"CA-B3-{args.degree:02d}-{N}-PI-EQW"
        rule = dict(
            id=rid, domain="ball", family="equal_weights", dimension=3,
            degree=args.degree, points=N, quality="PI", origin="found",
            status="proposed", author="Cubature Atlas numerical search",
            method=f"Near-antipodal projection of {src['id']}, moment-balanced pair thinning {history}, "
                   "Cartesian Gegenbauer/Jacobi orthogonal fixed-weight Gauss-Newton refit. "
                   + src.get("method", ""),
            reproduce=dict(script="code/ball_equal_warm_thin.py", seed=seeds, command=command),
            nodes=P.tolist(), weights=fixed_weights(N).tolist()
        )
        write_rule(args.out/(rule['id']+'.json'),rule)
        best=N
        B=Q.copy()
        print('accepted',rule['id'],flush=True)
        return True
    for target in args.points:
        if time.monotonic()>=deadline:
            break
        if target>=best or 3*(target//2) < len(sys.rows):
            continue
        Q=thin(B,target//2,args.degree,args.mode,args.seed)
        stage=min(deadline,time.monotonic()+35)
        Q,e=fit(sys,Q,stage,iters=100,verbose=True)
        print('fit count',target,'norm',e,flush=True)
        if save(Q,[len(X)*2,target]):
            # Progressive fixed-size pair removals, actually refitting at
            # every new point count, until the budget expires or a miss.
            history=[len(X)*2,target]
            for _ in range(args.max_removals):
                if time.monotonic()>=deadline:
                    break
                N=len(B)*2-args.step
                if N < 2 or 3*(N//2) < len(sys.rows):
                    break
                cand=thin(B,N//2,args.degree,args.mode,args.seed)
                cand,e=fit(sys,cand,min(deadline,time.monotonic()+12),iters=100)
                print('additional',N,e,flush=True)
                if not save(cand,history+[N]):
                    break
                history.append(N)
            break
    print('best',best,flush=True)
    return 0 if best<len(X)*2 else 1

if __name__=='__main__':
    raise SystemExit(main())
