"""Warm unrestricted box density/equal-weight fits using full Legendre rows."""
import argparse
import itertools
from pathlib import Path
import shlex
import time
import numpy as np
from scipy.spatial import cKDTree
import box_density_warm as base
from rule_io import load_rule, write_rule


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-rule",type=Path,required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--target",type=int,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    src=load_rule(args.from_rule)
    X=np.asarray(src["nodes"])
    dom,dim=src["domain"],X.shape[1]
    if dom not in ("square","cube","tesseract") or src["degree"]<args.degree:
        parser.error("Expected box source of sufficient degree")
    S=base.System(dim,args.degree)
    S.exps=np.array([e for e in itertools.product(range(args.degree+1),repeat=dim)
                     if 0<sum(e)<=args.degree])
    p=np.arccos(X)
    end=time.monotonic()+args.seconds
    rng=np.random.default_rng(args.seed)
    stride=5
    while len(p)>args.target and stride and time.monotonic()<end:
        x,w,_=S.evaluate(p)
        sep=cKDTree(x).query(x,k=2)[0][:,1]
        stride=min(stride,len(p)-args.target)
        accepted=False
        tried=set()
        for order in (np.argsort(w*sep),np.argsort(w),np.argsort(sep),rng.permutation(len(p))):
            if time.monotonic()>=end:
                break
            idx=tuple(sorted(order[:stride]))
            if idx in tried:
                continue
            tried.add(idx)
            q,err=S.fit(np.delete(p,order[:stride],axis=0),min(end,time.monotonic()+6))
            print("attempt",len(q),err,flush=True)
            if err>1e-12:
                continue
            x,w,_=S.evaluate(q)
            W=w*2**dim
            sep=cKDTree(x).query(x,k=2)[0][:,1].min()
            if sep<1e-5 or base.atlas.quality(W.min(),base.atlas.margin(dom,x))!="PI" or base.atlas.moment_residual(dom,args.degree,x,W)>base.atlas.RES_TOL or base.atlas.theoretical_weight_deviation(dom,x,W)>base.atlas.THEO_WEIGHT_TOL:
                continue
            p=q
            rid=f"CA-{base.atlas.SYM[dom]}-{args.degree:02d}-{len(W)}-PI-TW"
            cmd=shlex.join(["python","code/box_full_density_warm.py","--from-rule",str(args.from_rule),"--degree",str(args.degree),"--target",str(args.target),"--seconds",str(args.seconds),"--seed",str(args.seed),"--out",str(args.out)])
            old=src.get("reproduce",{})
            r=dict(id=rid,domain=dom,dimension=dim,degree=args.degree,points=len(W),family="theoretical_weights",quality="PI",origin="found",status="proposed",method="Full Legendre moment prescribed-weight warm deletion; "+src.get("method",""),reproduce=dict(script="code/box_full_density_warm.py",seed=old.get("seed",args.seed),command=old.get("command","")+" && "+cmd),nodes=x.tolist(),weights=W.tolist())
            args.out.mkdir(parents=True,exist_ok=True)
            write_rule(args.out/(rid+".json"),r)
            print("accepted",rid,"sep",sep,flush=True)
            accepted=True
            break
        if not accepted:
            stride//=2


if __name__=="__main__":
    main()
