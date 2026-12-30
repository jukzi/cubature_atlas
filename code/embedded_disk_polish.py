"""Snap and jointly polish a centrally symmetric embedded disk pair."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import qr
from scipy.spatial.distance import cdist
from flint import arb, arb_mat, ctx
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from verify_embedding import indices, target
from rule_io import unpack_rule, dumps_rule


def polish(rule):
    ctx.prec = 220
    p = np.asarray(rule["nodes"])
    info = rule["embedding"]
    low = dict(info["weights"])
    if info.get("extra_nodes"):
        raise ValueError("central polishing requires full embedding")
    distances = cdist(p[:,:2], -p[:,:2])
    mate = distances.argmin(1)
    if distances.min(1).max() >= 1e-8:
        raise ValueError("not nearly centrally symmetric")
    groups = []
    coord = []
    high = []
    lower = []
    support = []
    for i, j in enumerate(mate):
        if mate[j] != i or (i in low) != (j in low):
            raise ValueError("low support must be paired")
        if i > j:
            continue
        groups.append((i, j, len(coord) if i != j else None))
        if i != j:
            coord.extend((p[i,:2] - p[j,:2]) / 2)
        high.append((p[i,2] + p[j,2]) / 2)
        if i in low:
            support.append(len(groups)-1)
            lower.append((low[i]+low[j])/2)
    wb = len(coord)
    lb = wb+len(high)
    v = [arb(float(x)) for x in [*coord, *high, *lower]]
    E = [(s,e) for s,d in ((0,rule["degree"]), (1,info["degree"]))
         for e in indices("disk", d) if sum(e)%2==0]
    def matrix():
        F, J = [], []
        for side, (a,b) in E:
            f = -target("disk", (a,b))
            row = [arb(0)]*len(v)
            chosen = support if side else list(range(len(groups)))
            for wi,o in enumerate(chosen):
                i,j,c = groups[o]
                mult = 1 if i==j else 2
                x,y = v[c:c+2] if c is not None else (arb(0),arb(0))
                widx = lb+wi if side else wb+o
                m = mult*x**a*y**b
                f += v[widx]*m
                row[widx] = m
                if c is not None:
                    if a:
                        row[c] = mult*a*v[widx]*x**(a-1)*y**b
                    if b:
                        row[c+1] = mult*b*v[widx]*x**a*y**(b-1)
            F.append(f)
            J.append(row)
        return F,J
    for it in range(5):
        F,J = matrix()
        if it == 0:
            A = np.asarray([[float(x.mid()) for x in row] for row in J])
            scales = abs(A).max(axis=0)
            scales[scales==0] = 1
            _,_,piv = qr(A/scales,pivoting=True)
            selected = sorted(map(int,piv[:len(E)]))
            print("condition",np.linalg.cond(A[:,selected]/scales[selected]))
        dv = arb_mat([[row[j].mid() for j in selected] for row in J]).solve(arb_mat(len(E),1,F),algorithm="approx")
        for t,j in enumerate(selected):
            v[j] = (v[j]-dv[t,0]).mid()
    for o,(i,j,c) in enumerate(groups):
        x,y = map(float,v[c:c+2]) if c is not None else (0.,0.)
        w = float(v[wb+o])
        rule["nodes"][i] = [x,y,w]
        rule["nodes"][j] = [-x,-y,w]
        if o in support:
            low[i] = low[j] = float(v[lb+support.index(o)])
    info["weights"] = [[i,w] for i,w in sorted(low.items())]
    return rule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rule")
    parser.add_argument("--out",required=True)
    a = parser.parse_args()
    rule = polish(json.loads(Path(a.rule).read_text()))
    rule["method"] = "Exact antipodal expansion and joint 220-bit Newton refinement. "+rule["method"]
    rule["reproduce"]["command"] += f" && python code/embedded_disk_polish.py {a.rule} --out {a.out}"
    output = Path(a.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(dumps_rule(unpack_rule(rule)))


if __name__ == "__main__":
    main()
