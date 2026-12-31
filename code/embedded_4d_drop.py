"""Warm full-overlap pair deletion, with independent support constraints."""
import argparse
import time
from pathlib import Path
import numpy as np
import embedded_search as es
from rule_io import load_rule,write_rule

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--target",type=int,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--seconds",type=int,default=60)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    r=load_rule(args.source)
    d,q=r["domain"],r["degree"]
    rng=np.random.default_rng(args.seed)
    x,w=np.array(r["nodes"]),np.array(r["weights"])
    ids=np.array([i for i,v in r["embedding"]["weights"]])
    v=np.array([v for i,v in r["embedding"]["weights"]])
    order=np.r_[ids,np.setdiff1d(np.arange(len(x)),ids)]
    x,w=x[order],w[order]
    vol=es.atlas.VOL[d]
    end=time.monotonic()+args.seconds
    n=len(w)
    k=len(v)
    args.out.mkdir(parents=True,exist_ok=True)
    for count in range(n-1,args.target-1,-1):
        success=False
        for trial,i in enumerate(rng.permutation(np.argsort(w[k:])+k)):
            if time.monotonic()>end:
                return
            xx=np.delete(x,i,axis=0)
            ww=np.delete(w,i)
            j=k+np.argmin(np.linalg.norm(xx[k:]-x[i],axis=1))
            ww[j]+=w[i]
            p=es.chart(d,xx)
            s=es.PairSystem(d,q,count,k,min(end,time.monotonic()+7))
            result=s.solve(p,ww/vol,v/vol,max_evaluations=500)
            if result is None:
                continue
            x,w,v=es.pair_parts(result)[:3]
            cmd=f"python code/embedded_4d_drop.py --source {args.source} --target {args.target} --seed {args.seed} --seconds {args.seconds} --out results"
            rr=es.candidate_record(d,q,result,(args.source,r),cmd,args.seed)
            rr["reproduce"]["script"]="code/embedded_4d_drop.py"
            rr["method"]="Delete upper-only node and transfer mass to nearest upper-only neighbour before joint refit. "+rr["method"]
            write_rule(args.out/(rr["id"]+".json"),rr)
            print("FOUND",rr["id"],flush=True)
            success=True
            break
        if not success:
            break

if __name__=="__main__":
    main()
