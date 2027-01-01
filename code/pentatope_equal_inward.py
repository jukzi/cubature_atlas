"""Warm inward refinement of an Atlas-owned fixed-equal C5 pentatope rule.

Contract all barycentric representatives towards the centroid, then restore
all the invariant moment equations with the ordinary orthogonal C5 solver.
The centroid (if present) stays exact and every mass remains V/N. This is a
numerical search; the ordinary independent strict verifier certifies output.
"""
import argparse
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

from equal_lm_4d import Model, solve, min_distance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from pentatope_equal_cyclic_proof import orbit_centres
from rule_io import load_rule, dumps_rule, with_symmetry


def pull(source, contraction, maxit=40, patience=12):
    if (source["domain"] != "pentatope" or source.get("origin") != "found"
            or source["family"] != "equal_weights" or source.get("status") == "locked"):
        raise ValueError("Expected an Atlas-owned equal-weight pentatope rule")
    X=source["nodes"]
    W=source["weights"]
    N=len(X)
    if N%5 not in (0,1) or N<5 or any(abs(w-Fraction(1,24*N)) > Fraction(1,24*N*10**12) for w in W):
        raise ValueError("Not a fixed-equal C5 candidate")
    fixed=N%5
    centres=[i for i,p in enumerate(X)
             if max(abs(x-Fraction(1,5)) for x in p)<=Fraction(1,10**12)
             and abs(1-sum(p)-Fraction(1,5))<=Fraction(1,10**12)]
    if len(centres)!=fixed:
        raise ValueError("Incorrect number of C5 fixed nodes")
    matched=orbit_centres([p for i,p in enumerate(X) if i not in centres])
    if matched is None:
        raise ValueError("No complete cyclic point orbits")
    reps=np.asarray(matched[0],dtype=float)
    bary=np.column_stack([reps,1-reps.sum(axis=1)])
    bary=bary*(1-5*contraction)+contraction
    if bary.min()<=0:
        raise ValueError("Inward contraction does not reach the strict interior")
    model=Model("pentatope",source["degree"],"c5")
    u,err=solve(model,np.sqrt(bary),N,fixed,maxit=maxit,patience=patience)
    sep,pts=min_distance(model,u,fixed)
    margin=min(float(pts.min()),float((1-pts.sum(axis=1)).min()))
    print(f"orthogonal residual {err:.6g}, interior margin {margin:.6g}, separation {sep:.6g}",flush=True)
    if err>=3e-13 or margin<=1e-7 or sep<=1e-5:
        raise ValueError("No sufficiently accurate and strictly interior refit")
    result=dict(source,nodes=pts.tolist(),weights=[1/24/N]*N,status="proposed")
    result["method"]="Warm inward centroid contraction and fixed-equal C5 re-fit; "+source["method"]
    return with_symmetry(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--contraction",type=float,default=2e-5)
    parser.add_argument("--maxit",type=int,default=40)
    parser.add_argument("--patience",type=int,default=12)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if not 0<args.contraction<0.2 or min(args.maxit,args.patience)<1:
        parser.error("Expected positive iteration limits and contraction in (0,1/5)")
    source=load_rule(args.source,parse_float=Fraction)
    rule=pull(source,args.contraction,args.maxit,args.patience)
    reproduce=dict(source["reproduce"])
    reproduce["script"]="code/pentatope_equal_inward.py"
    reproduce["command"]+=f" && python code/pentatope_equal_inward.py --source {args.source} --contraction {args.contraction} --maxit {args.maxit} --patience {args.patience} --out {args.out}"
    rule["reproduce"]=reproduce
    args.out.mkdir(parents=True,exist_ok=True)
    dest=args.out/(rule["id"]+".json")
    with dest.open("x",encoding="utf-8") as file:
        file.write(dumps_rule(rule))
    print(dest)


if __name__=="__main__":
    main()
