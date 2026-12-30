"""Small shell boundary-collocated rules with independent spherical traces.

Degree seven: exact rational squared radii and normalized volume orbit masses.
Both boundary layers contain axis, edge-diagonal and body-diagonal directions
(the 26-point sphere support). The two internal orbits split the radial mass.
"""
import argparse
from fractions import Fraction as F
import itertools
import math
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from rule_io import write_rule

def radial(k):
    return F(3,2*k+3)*(1-F(1,2)**(2*k+3))/(1-F(1,2)**3)

def spherical_moment(a):
    def dfact(k):
        return math.prod(range(k,0,-2))
    return F(math.prod(dfact(i-1) for i in a),dfact(sum(a)+1))

def exponents(n):
    return [(a,b,c) for a in range(0,n+1,2)
            for b in range(0,min(a,n-a)+1,2)
            for c in range(0,min(b,n-a-b)+1,2)]

def orbit(k):
    return sorted({tuple(s*v for s,v in zip(sig,p))
                   for sig in itertools.product((-1,1),repeat=3)
                   for p in set(itertools.permutations([1]*k+[0]*(3-k)))})

def exact_column(k,t,exps):
    O=orbit(k)
    return [F(sum(all(not e or p[i] for i,e in enumerate(a)) for p in O),len(O))*(t/k)**(sum(a)//2)
            for a in exps]

def solve_rational(A,b):
    # Square exact Gaussian elimination.
    rows=[list(r)+[v] for r,v in zip(A,b)]
    for i in range(len(rows)):
        j=next(j for j in range(i,len(rows)) if rows[j][i])
        rows[i],rows[j]=rows[j],rows[i]
        p=rows[i][i]
        rows[i]=[x/p for x in rows[i]]
        for j in range(len(rows)):
            if j!=i:
                p=rows[j][i]
                rows[j]=[x-p*y for x,y in zip(rows[j],rows[i])]
    return [row[-1] for row in rows]

def degree7(layout):
    if layout==66:
        inner=[(1,F(73,100)),(3,F(3,5))]
        last=F(5803003,100000000)
    elif layout==70:
        inner=[(1,F(77,100)),(2,F(62,100))]
        last=F(3540374,100000000)
    else:
        raise ValueError("unsupported layout")
    layout=[(k,t) for k in (1,2,3) for t in (F(1,4),F(1))]+inner
    E=exponents(7)
    columns=[exact_column(k,t,E) for k,t in layout]
    target=[radial(sum(a)//2)*spherical_moment(a) for a in E]
    rhs=[v-last*col for v,col in zip(target,columns[0])]
    w=[last]+solve_rational(list(zip(*columns[1:])),rhs)
    assert all(v>0 for v in w)
    assert all(sum(a*b for a,b in zip(row,w))==v for row,v in zip(zip(*columns),target))
    X,W=[],[]
    for (k,t),mass in zip(layout,w):
        O=orbit(k)
        a=math.sqrt(float(t/k))
        for p in O:
            X.append([v*a for v in p])
            W.append(float(mass/len(O))*7*math.pi/6)
    return X,W

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points",type=int,choices=(66,70),required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    X,W=degree7(a.points)
    N=len(X)
    rid=f"CA-H3-07-{N}-PI-SBP"
    data=dict(id=rid,domain="shell",dimension=3,degree=7,points=N,
              quality="PI",family="boundary_collocated",status="proposed",origin="found",
              author="OpenAI Codex (AI-assisted)",
              method="Exact rational squared-radius and orbit-mass fit with two interior orbits and positive 26-point spherical traces on both boundaries.",
              reproduce=dict(script="code/shell_boundary_layers.py",seed=None,command=f"python code/shell_boundary_layers.py --points {a.points} --out results"),
              nodes=X,weights=W)
    a.out.mkdir(parents=True,exist_ok=True)
    write_rule(a.out/(rid+".json"),data)
if __name__=="__main__":
    main()
