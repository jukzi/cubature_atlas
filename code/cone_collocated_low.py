"""Small analytic boundary-collocated circular cone rules of degrees 1-3.

Use rational orbit masses in the normalized volume measure, calculated
from z moments and the planar second moments. Facet quadrature weights
are independent of these volume weights.
"""
import argparse
from fractions import Fraction as F
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from rule_io import write_rule

def rule(degree):
    nodes, weights = [], []
    def add(x,y,z,m):
        nodes.append([float(x),float(y),float(z)])
        weights.append(float(m)*math.pi/3)
    def pair(axis,r,z,m):
        for s in [-1,1]:
            add(s*r if axis==0 else 0,s*r if axis==1 else 0,z,m/2)
    def ring(r,z,m):
        pair(0,r,z,m/2)
        pair(1,r,z,m/2)
    if degree==1:
        add(0,0,0,F(1,4))
        pair(0,1,1,F(3,4))
    elif degree==2:
        # Base pair radii 1 and sqrt(1/3). Mantle has rim x pair,
        # y pair at z=3/5 and apex. Add one internal axis point.
        m=F(3,10)
        t=F(3,5)
        base=F(3,5)-F(27,25)*m
        s=F(18,25)*m/(F(3,20)+F(12,25)*m)
        interior=(F(3,20)+F(12,25)*m)/s
        add(0,0,0,1-m-base-interior)
        add(0,0,s,interior)
        pair(0,1,1,F(3,20))
        pair(1,math.sqrt(1/3),1,base-F(3,20))
        pair(1,t,t,m)
    elif degree==3:
        # Mantle exact degree-three z-Lobatto heights 0,3/5,1.
        # Base disk: centre and four rim points. The free axis
        # node at 3/4 makes the volume third height moment exact.
        add(0,0,0,F(1,45))
        add(0,0,F(3,4),F(16,45))
        add(0,0,1,F(1,10))
        ring(F(3,5),F(3,5),F(25,72))
        ring(1,1,F(7,40))
    N=len(nodes)
    rid=f"CA-K3-{degree:02}-{N}-PI-SBP"
    return dict(id=rid,domain="cone",dimension=3,degree=degree,points=N,
                quality="PI",family="boundary_collocated",status="proposed",origin="found",
                author="OpenAI Codex (AI-assisted)",
                method="Analytic D2 orbit construction using independent positive base-disk and mantle quadrature.",
                reproduce=dict(script="code/cone_collocated_low.py",seed=None,command=f"python code/cone_collocated_low.py --degree {degree} --out results"),
                nodes=nodes,weights=weights)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree",type=int,choices=(1,2,3),required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    r=rule(a.degree)
    a.out.mkdir(parents=True,exist_ok=True)
    write_rule(a.out/(r["id"]+".json"),r)
if __name__=="__main__":
    main()
