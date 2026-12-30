"""Reproduce the fixed empirical lower-envelope factors from a rule-tree revision.

Run by hand, not during publishing or search. The input is the canonical file
names on a trusted main revision, not the current displayed rule of a degree.
"""
import argparse
import json
from math import ceil, floor
import re
import subprocess
from pathlib import Path
import numpy as np
from efficiency_reference import DIM, mathematical_reference

ROOT = Path(__file__).resolve().parents[1]
MODEL = {
    "interpolation": (4,1), "boundary": (5,1), "equal": (0,2),
}
METHOD = ("10th percentile of best exact-degree PI counts / unrounded mathematical reference, "
          "rounded down to 0.01; sample q>=11 if >=5 grades, otherwise q>=5 if >=3 grades; "
          "for interpolation only degrees with intentional interpolation rules, including a "
          "smaller collocated rule at same degree if available.")


def calibrate(paths, revision):
    best = {}
    for path in paths:
        match = re.search(r"/CA-[^-]+-(\d+)-(\d+)-(PI)-",path)
        if not match or not path.endswith(".json"):
            continue
        parts = path.split("/")
        if "interpolation" in parts:
            kind = "interpolation"
        elif any(k in parts for k in ("boundary_collocated","recursive_collocated","gauss_lobatto_1852")):
            kind = "boundary"
        elif any(k in parts for k in ("equal_weights","equal_weights_1874")):
            kind = "equal"
        else:
            continue
        dom = parts[3] if parts[1] == "literature" else parts[-2]
        if dom == "hypersphere":
            dom = "sphere3"
        if dom not in DIM:
            continue
        degree, count = map(int, match.groups()[:2])
        rows = best.setdefault((kind,dom),{})
        rows[degree] = min(rows.get(degree,count),count)
    factors = {}
    # Stable historical output order.
    order = {"boundary":0,"equal":1,"interpolation":2}
    for (kind,dom),rows in sorted(best.items(),key=lambda x:(order[x[0][0]],x[0][1])):
        if kind == "boundary" and dom == "interval":
            continue  # exact attained Lobatto formula
        if kind == "interpolation":
            boundary = best.get(("boundary",dom),{})
            rows = {q:min(n,boundary.get(q,n)) for q,n in rows.items()}
        g,w = MODEL[kind]
        qs = sorted(q for q in rows if q>=11)
        if len(qs)<5:
            qs = sorted(q for q in rows if q>=5)
        if len(qs)<3:
            continue
        baselines = [mathematical_reference(dom,q,g,w)[0] for q in qs]
        ratios = [rows[q]/v for q,v in zip(qs,baselines)]
        factor = floor((float(np.quantile(ratios,.1))+1e-10)*100)/100
        if factor<=0:
            continue
        factors.setdefault(kind,{})[dom] = {
            "factor":factor,"min_degree":qs[0],"max_degree":qs[-1],"samples":len(qs),
            "below":sum(ceil(v*factor-1e-10)<=rows[q] for q,v in zip(qs,baselines)),
        }
    return {"source_revision":revision,"method":METHOD,"factors":factors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    revision = subprocess.check_output(["git","rev-parse",args.revision],cwd=ROOT,text=True).strip()
    paths = subprocess.check_output(["git","ls-tree","-r","--name-only",revision,"rules"],cwd=ROOT,text=True).splitlines()
    print(json.dumps(calibrate(paths,revision),indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
