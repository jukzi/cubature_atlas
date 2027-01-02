"""Warm-degree continuation for fixed-weight ball rules from compact lower degree."""
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import ball_equal_free_search as b
from build_atlas import moment_residual, margin, VOL, theoretical_weight_deviation
from ball_tw_orthogonal import TW
from rule_io import load_rule, write_rule

def search(args):
    src=load_rule(args.source)
    X=np.asarray(src["nodes"])
    deadline=time.monotonic()+args.seconds
    theoretical=args.family=="theoretical_weights"
    system=TW if theoretical else b.System
    tag="TW" if theoretical else "EQW"
    for target in args.counts:
        if time.monotonic()>deadline:
            break
        Y=b.warm_resize(X,target,args.seed+target)
        for q in range(src["degree"],args.degree+1):
            Y,err=b.fit(system(q),Y,min(deadline,time.monotonic()+args.fit_seconds),iters=400)
            print("degree",q,"nodes",len(Y),"norm",err,flush=True)
            if err>1e-10:
                break
        else:
            for _ in range(5):
                if args.separation<=0 or time.monotonic()>deadline:
                    break
                d,j=cKDTree(Y).query(Y,k=2)
                if d[:,1].min()>=args.separation:
                    break
                Z=Y.copy()
                ids=np.flatnonzero(d[:,1]<args.separation)
                for i in ids:
                    delta=Y[i]-Y[j[i,1]]
                    length=np.linalg.norm(delta)
                    if length<1e-12:
                        delta=np.random.default_rng(args.seed+i).normal(size=3)
                        length=np.linalg.norm(delta)
                    Z[i]+=.65*args.separation*delta/length
                Z/=np.maximum(1,np.linalg.norm(Z,axis=1)/.999)[:,None]
                Z,e=b.fit(system(args.degree),Z,min(deadline,time.monotonic()+15),iters=120)
                sepnew=cKDTree(Z).query(Z,k=2)[0][:,1].min()
                print("separation polish",sepnew,e,flush=True)
                if e<1e-10 and sepnew>d[:,1].min():
                    Y=Z
            if theoretical:
                rho=np.sqrt(1-np.sum(Y*Y,axis=1))
                W=VOL["ball"]*rho/rho.sum()
            else:
                W=np.full(target,VOL["ball"]/target)
            sep=cKDTree(Y).query(Y,k=2)[0][:,1].min()
            res=moment_residual("ball",args.degree,Y,W)
            print("candidate",target,res,"sep",sep,"margin",margin("ball",Y),flush=True)
            if res>1e-13 or sep<1e-5 or margin("ball",Y)<=0 or (theoretical and theoretical_weight_deviation("ball",Y,W)>1e-13):
                continue
            rid=f"CA-B3-{args.degree:02d}-{target}-PI-{tag}"
            script="code/ball_equal_lift.py"
            previous=src["reproduce"]
            srcpath=(f"results/{args.source.name}" if args.source.parent.name in ("work","results","polish") else f"rules/atlas/asym/{args.family}/ball/{args.source.name}")
            cmd=previous["command"]+" && "+f"python {script} --source {srcpath} --family {args.family} --degree {args.degree} --counts {' '.join(map(str,args.counts))} --seed {args.seed} --seconds {args.seconds} --fit-seconds {args.fit_seconds} --separation {args.separation} --out results"
            record=dict(id=rid,domain="ball",family=args.family,dimension=3,degree=args.degree,points=target,quality="PI",origin="found",status="proposed",method="Warm split lower-degree fixed-weight rule and continuation in polynomial degree; "+src["method"],reproduce=dict(script=script,seed=previous.get("seed",args.seed),command=cmd),nodes=Y.tolist(),weights=W.tolist())
            write_rule(args.out/(rid+".json"),record)
            X=Y
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--separation",type=float,default=0.0)
    p.add_argument("--family",choices=("equal_weights","theoretical_weights"),default="equal_weights")
    p.add_argument("--counts",type=int,nargs="+",required=True)
    for k,v in [("degree",18),("seed",947),("seconds",120),("fit-seconds",30)]:
        p.add_argument("--"+k,type=int,default=v)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    search(args)
