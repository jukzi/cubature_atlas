"""Start from an almost-exact union of two positive rules, then remove high-only nodes."""
import argparse
from pathlib import Path
import shlex
import time

import numpy as np
from scipy.spatial.distance import cdist

import embedded_search as es
from rule_io import write_rule


def initial(upper,lower,volume):
    _,_,x,w = upper
    _,_,y,v = lower
    # Merge exactly coinciding coordinates; all lower support remains shared.
    points = list(y.copy())
    wh = list(np.zeros(len(y)))
    for p,mass in zip(x,w):
        d = np.linalg.norm(np.array(points)-p,axis=1)
        j = int(d.argmin())
        if d[j]<1e-10:
            wh[j] += mass
        else:
            points.append(p)
            wh.append(mass)
    wh = np.maximum(wh,1e-5/len(wh))
    wh = wh/wh.sum()
    return np.array(points),wh*volume,v*volume


def drop(x,w,i):
    xx = np.delete(x,i,axis=0)
    ww = np.delete(w,i)
    j = np.argmin(np.linalg.norm(xx-x[i],axis=1))
    ww[j] += w[i]
    return xx,ww


def solve(domain,deg,x,w,v,end,nfev=300):
    if time.monotonic()>=end:
        return None
    s = es.PairSystem(domain,deg,len(w),len(v),end)
    return s.solve(es.chart(domain,x),w/w.sum(),v/v.sum(),nfev)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=("disk","sphere"),required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--target",type=int,required=True)
    parser.add_argument("--upper-index",type=int,default=0)
    parser.add_argument("--lower-index",type=int,default=0)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    domain,degree = a.domain,a.degree
    upper = list(es.candidate_sources(domain,degree,es.ROOT/"rules"))[a.upper_index]
    lower = list(es.candidate_sources(domain,degree-2,es.ROOT/"rules"))[a.lower_index]
    volume = es.atlas.VOL[domain]
    x,w,v = initial(upper,lower,volume)
    end = time.monotonic()+a.seconds
    rng = np.random.default_rng(a.seed)
    cmd = shlex.join(["python","code/embedded_union_reduce.py","--domain",domain,"--degree",str(degree),
                      "--target",str(a.target),"--upper-index",str(a.upper_index),"--lower-index",str(a.lower_index),
                      "--seed",str(a.seed),"--seconds",str(a.seconds),"--out","results"])
    a.out.mkdir(parents=True,exist_ok=True)
    result = solve(domain,degree,x,w,v,min(end,time.monotonic()+8))
    if result is None:
        return
    x,w,v = result
    def save():
        r = es.candidate_record(domain,degree,(x,w,v),upper[:2],cmd,a.seed)
        r["reproduce"]["script"]="code/embedded_union_reduce.py"
        r["method"] = ("Positive warm union, merged shared coordinates, and sequential high-only elimination. "
                       + "Warm low rule: " + lower[1]["id"] + ". " + r["method"])
        write_rule(a.out/(r["id"]+".json"),r)
        print("FOUND",r["id"],len(v),flush=True)
    # No oversized candidate should be submitted; save valid intermediate
    # rules to permit later continuation of a difficult elimination.
    save()
    while len(w)>a.target and len(w)>len(v)+1 and time.monotonic()<end:
        ids = np.arange(len(v),len(w))
        d = cdist(x[ids],x)
        d[np.arange(len(ids)),ids] = np.inf
        # The nearest weak point is typically easiest to absorb.
        score = w[ids]*np.min(d,axis=1)
        order = ids[np.argsort(score)]
        if len(order)>5:
            order = np.r_[order[:5],rng.permutation(order[5:])]
        found = False
        for i in order:
            xx,ww=drop(x,w,i)
            best = solve(domain,degree,xx,ww,v,min(end,time.monotonic()+3))
            if best is not None:
                x,w,v = best
                save()
                found = True
                break
            if time.monotonic()>=end:
                break
        if not found:
            break

if __name__=="__main__":
    main()
