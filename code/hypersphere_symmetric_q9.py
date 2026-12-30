"""Positive 128-node B4 hypersphere cubature of degree nine."""
import argparse
from itertools import permutations, product
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import write_rule

def orbit(squared):
    return np.array([np.sqrt(v)*signs for v in set(permutations(squared))
                     for signs in product(*[(-1,1) if z else (1,) for z in v])])

def construct():
    t = (-6+3*np.sqrt(6))/4
    a = 3*(40*t**3-8*t**2+9*t-3)/(640*t**3)
    b = (40*t*t+24*t-9)/(160*t*t)
    c = 9*(40*t*t-48*t+9)/(640*t*(t-1))
    d = -9/(640*t**3*(t-1))
    X = [orbit(v) for v in ((1,0,0,0),(.5,.5,0,0),(1/3,1/3,1/3,0),(t/3,t/3,t/3,1-t))]
    W = [np.full(len(x), w*2*np.pi**2/len(x)) for x,w in zip(X,(a,b,c,d))]
    return np.vstack(X), np.concatenate(W)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    X,W=construct()
    key="CA-S3-09-128-PI-MSYM"
    script="code/hypersphere_symmetric_q9.py"
    rule=dict(id=key,domain="sphere3",family="minimal_fully_symmetric",
              degree=9,dimension=4,points=len(X),quality="PI",status="proposed",
              origin="found",symmetry="full",nodes=X.tolist(),weights=W.tolist(),
              method="Analytic four B4 orbits; angular parameter solves 8t² + 24t − 9 = 0 after elimination of invariant moment masses.",
              reproduce=dict(script=script,command=f"python {script} --out results"))
    args.out.mkdir(exist_ok=True,parents=True)
    write_rule(args.out/(key+".json"),rule)

if __name__=="__main__":
    main()
