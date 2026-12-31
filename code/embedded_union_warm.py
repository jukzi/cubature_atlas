"""Warm two-rule union fit with sequential upper-only node deletion."""
import argparse
import shlex
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
import embedded_search as es
from rule_io import load_rule, write_rule

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upper", type=Path, required=True)
    parser.add_argument("--lower", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--warm-mass", type=float, default=1e-5)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--trial-seconds", type=float, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    up, lo = load_rule(a.upper), load_rule(a.lower)
    domain = up["domain"]
    assert domain == lo["domain"] and lo["degree"] >= a.degree - 2
    v = es.atlas.VOL[domain]
    x = np.asarray(lo["nodes"]).copy()
    wl = np.asarray(lo["weights"])/v
    wh = np.zeros(len(x))
    for node, w in zip(up["nodes"], up["weights"]):
        dist = np.linalg.norm(x-node, axis=1)
        if dist.min()<1e-10:
            wh[dist.argmin()] += w/v
        else:
            x = np.vstack([x,node])
            wh = np.r_[wh,w/v]
    wh = np.maximum(wh, a.warm_mass/len(wh))
    wh /= wh.sum()
    rng = np.random.default_rng(a.seed)
    end = time.monotonic()+a.seconds
    a.out.mkdir(exist_ok=True,parents=True)
    cmd = "python code/embedded_union_warm.py "+shlex.join(sys.argv[1:])

    def solve(x, wh):
        return es.PairSystem(domain,a.degree,len(wh),len(wl),min(end,time.monotonic()+a.trial_seconds)).solve(
            es.chart(domain,x),wh/wh.sum(),wl/wl.sum(),max_evaluations=450)

    r = solve(x,wh)
    if r is None:
        return
    while True:
        x, wh, wl = r[:3]
        rec = es.candidate_record(domain,a.degree,r,(a.upper,up),cmd,a.seed)
        rec["method"] = "Warm two-rule union and high-only elimination; lower source "+lo["id"]+". "+rec["method"]
        rec["reproduce"]["script"]="code/embedded_union_warm.py"
        write_rule(a.out/(rec["id"]+".json"),rec)
        print("FOUND",rec["id"],len(wl),flush=True)
        if len(wh)<=a.target or time.monotonic()>=end:
            return
        ids = np.arange(len(wl),len(wh))
        d = cdist(x[ids],x)
        d[np.arange(len(ids)),ids] = np.inf
        rank = ids[np.argsort(wh[ids]*d.min(axis=1))]
        rank = np.r_[rank[:4], rng.permutation(rank[4:])]
        found = False
        for i in rank:
            if time.monotonic()>=end:
                break
            xx, ww = np.delete(x,i,axis=0), np.delete(wh,i)
            ww[np.argmin(np.linalg.norm(xx-x[i],axis=1))] += wh[i]
            r = solve(xx,ww)
            if r:
                found = True
                break
        if not found:
            return

if __name__=="__main__":
    main()
