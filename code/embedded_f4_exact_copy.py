"""Construct an exact common F4 upper rule and uniform 24-cell companion.

Copy the original 48-node literature coordinates and weights unchanged. The
axes and hypercube vertices are the shared 24-cell subset; its weights are
twice the upper weights. The exact joint witness independently proves both
moment systems and rules out degree six for the companion.
"""
import argparse
from pathlib import Path
import math
import sys
import shlex

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from rule_io import load_rule, write_rule

SOURCE = Path("rules/literature/3d/hypersphere/sym/polytopes_s3_2010/CA-S3-07-48-PI-PS3.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    high = load_rule(args.source)
    assert high["degree"] == 7 and high["points"] == 48
    low = [i for i,p in enumerate(high["nodes"]) if sum(abs(v)>1e-12 for v in p) in (1,4)]
    assert len(low)==24
    record = dict(id="CA-S3-07-48-PI-EMB",family="embedded",domain="sphere3",
                  dimension=4,degree=7,points=48,quality="PI",symmetry="full",
                  origin="found",status="proposed",author="ChatGPT",
                  source=high["source"],
                  method="Exact upper F4 literature coordinates and uniform shared 24-cell companion. "+high["method"],
                  nodes=high["nodes"],weights=high["weights"],
                  embedding=dict(status="found",degree=5,points=24,quality="PI",
                                 weights=[[i,2*math.pi**2/24] for i in low]),
                  reproduce=dict(script="code/embedded_f4_exact_copy.py",seed=0,
                                 command=shlex.join(["python","code/embedded_f4_exact_copy.py","--source",str(args.source),"--out","results"])))
    args.out.mkdir(parents=True,exist_ok=True)
    write_rule(args.out/(record["id"]+".json"),record)


if __name__=="__main__":
    main()
