"""Reproduce the exact degree-nine 48-node positive ball construction.

Derived by identifying the four pentagonal rings in the numerical rule
from #2203, then replacing the negligible extra pair with an axial split.
The proof module supplies an exact algebraic witness, independent of the
old numerical fit and with no nonlinear solve.
"""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from ball_d5d_proof import witness
from rule_io import write_rule


def rule():
    points=witness()
    return dict(id="CA-B3-09-48-PI-MPC",domain="ball",
                family="minimal_pointcount_for_degree_n_PI",dimension=3,
                degree=9,points=48,quality="PI",origin="found",status="proposed",
                author="Cubature Atlas numerical search; exact D5d reconstruction",
                method="Exact algebraic D5d reconstruction of the numerical fivefold rings from PR #2203; two vertex-latitude shells, one face-latitude shell, four positive axial pairs; rational moment identities.",
                reproduce=dict(script="code/ball_d5d_48.py",
                               command="python code/ball_d5d_48.py --out DIR"),
                nodes=[[float(x.mid()) for x in p] for p,_ in points],
                weights=[float(w.mid()) for _,w in points])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    write_rule(args.out/"CA-B3-09-48-PI-MPC.json",rule())


if __name__=="__main__":
    main()
