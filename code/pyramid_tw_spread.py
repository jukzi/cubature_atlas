"""Warm lower-degree continuation and point removal for fixed-density facets."""
import argparse
from pathlib import Path
import shlex
import time
import numpy as np
from scipy.spatial import cKDTree
import facet_theoretical_search as fs
from rule_io import load_rule,write_rule
from facet_weight_search import reduced_angles


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-rule",type=Path,required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--equal",action="store_true")
    parser.add_argument("--target",type=int,required=True)
    parser.add_argument("--seconds",type=float,default=120)
    parser.add_argument("--initial-stride",type=int,default=3)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    src=load_rule(args.from_rule)
    dom=src["domain"]
    B=fs.Basis(dom,args.degree,check_ortho=False)
    deadline=time.monotonic()+args.seconds
    rng=np.random.default_rng(args.seed)
    X=np.asarray(src["nodes"])
    X0=X.copy()
    if dom=="prism":
        X0[:,0]/=1-X0[:,1]
        X0[:,2]=(1+X0[:,2])/2
    elif dom=="triangle":
        X0[:,0]/=1-X0[:,1]
    else:
        X0[:,:2]=(1+X0[:,:2]/(1-X0[:,2:]))/2
    p=np.arccos(np.clip(1-2*X0,-1,1))
    stride=args.initial_stride
    while time.monotonic()<deadline and len(p)>args.target:
        X,W,*_=fs.arrays(B,p,args.equal)
        sep=cKDTree(X).query(X,k=2)[0][:,1]
        stride=min(stride,len(p)-args.target)
        good=False
        tried=set()
        for order in (np.argsort(W*sep),np.argsort(sep),np.argsort(W),rng.permutation(len(p))):
            if time.monotonic()>=deadline:
                break
            removed=tuple(sorted(order[:stride]))
            if removed in tried:
                continue
            tried.add(removed)
            q,err=fs.fit(B,np.delete(p,order[:stride],axis=0),min(deadline,time.monotonic()+20),equal=args.equal)
            print("attempt",len(q),err,flush=True)
            result=fs.valid(B,args.degree,q,args.equal) if err<1e-12 else None
            # Warm correction in the nullspace basin: separate converged near-duplicates
            # and refit well inside the geometry guard. Do not waive stock checks.
            for attempt in range(3):
                if result is not None or err>1e-11 or time.monotonic()>=deadline:
                    break
                x,*_=fs.arrays(B,q,args.equal)
                d,j=cKDTree(x).query(x,k=2)
                bad=np.flatnonzero(d[:,1]<0.002)
                if not len(bad): break
                ids=np.unique(np.r_[bad,j[bad,1]])
                q[ids]+=rng.normal(0,.02*(attempt+1),(len(ids),3))
                q,err=fs.fit(B,q,min(deadline,time.monotonic()+14),equal=args.equal)
                print("spread",len(q),attempt,err,flush=True)
                result=fs.valid(B,args.degree,q,args.equal) if err<1e-12 else None
            if result is None:
                continue
            p=q
            X,W=result
            n=len(W)
            tag="EQW" if args.equal else "TW"
            rid=f"CA-{fs.atlas.SYM[dom]}-{args.degree:02d}-{n}-PI-{tag}"
            cmd=shlex.join(["python","code/pyramid_tw_spread.py","--from-rule",str(args.from_rule),"--degree",str(args.degree),"--target",str(args.target),"--seconds",str(args.seconds),"--seed",str(args.seed),"--initial-stride",str(args.initial_stride),"--out",str(args.out)])
            if args.equal:
                cmd+=" --equal"
            old=src.get("reproduce",{})
            if old.get("command"):
                cmd=old["command"]+" && "+cmd
            r=dict(id=rid,domain=dom,dimension=X.shape[1],degree=args.degree,points=n,family="equal_weights" if args.equal else "theoretical_weights",quality="PI",origin="found",status="proposed",author="OpenAI Codex (AI-assisted)",method="Warm lower-degree separation-and-refit prescribed-weight continuation and node deletion with orthogonal collapsed basis; "+src.get("method",""),reproduce=dict(script="code/pyramid_tw_spread.py",seed=old.get("seed",args.seed),command=cmd),nodes=X.tolist(),weights=W.tolist())
            args.out.mkdir(exist_ok=True,parents=True)
            write_rule(args.out/(rid+".json"),r)
            print("accepted",rid,flush=True)
            good=True
            break
        if not good:
            stride//=2
            if stride==0:
                break


if __name__=="__main__":
    main()
