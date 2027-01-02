"""Warm embedded search from two independently proved formulas.

Keep independent high and low weights on a deduplicated physical union.
Merge nearest unmatched nodes, or delete nodes, while solving both complete
moment systems jointly. Symmetric searches operate on whole aligned orbits.
"""
import argparse
from dataclasses import dataclass
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

import embedded_search as es
from rule_io import load_rule, unpack_rule, write_rule

MATCH_TOL = 1e-10


def pack_union(high, low, wh, wl, pairs):
    """Shared high nodes first; one-to-one pairs retain independent masses."""
    hi, lo = zip(*pairs) if pairs else ((), ())
    order = [*hi, *[i for i in range(len(high)) if i not in hi]]
    order_low = [*lo, *[i for i in range(len(low)) if i not in lo]]
    x = high[order].copy()
    s = len(pairs)
    if s:
        x[:s] = .5*(high[list(hi)]+low[list(lo)])
    return es.pair_result(np.vstack((x,low[order_low[s:]])),wh[order],wl[order_low],s)


def exact_union(up, lo):
    high,low = np.asarray(up["nodes"]), np.asarray(lo["nodes"])
    wh,wl = np.asarray(up["weights"]), np.asarray(lo["weights"])
    distances, indices = cKDTree(high).query(low)
    pairs = []
    used = set()
    for j in np.argsort(distances):
        i = int(indices[j])
        if distances[j] <= MATCH_TOL and i not in used:
            pairs.append((i,int(j)))
            used.add(i)
    return pack_union(high,low,wh,wl,pairs)


def merge_starts(result, trials=12):
    """Closest high-only/low-only nodes, retaining both independent masses."""
    x,wh,wl,s = es.pair_parts(result)
    n,k = len(wh),len(wl)
    if s==n or s==k:
        return
    distances, indices = cKDTree(x[s:n]).query(x[n:], k=min(3,n-s))
    distance = np.asarray(distances).reshape(k-s,-1)
    index = np.asarray(indices).reshape(k-s,-1)
    candidates = sorted((float(distance[j,a]),int(index[j,a]),j)
                        for j in range(k-s) for a in range(distance.shape[1]))
    for _,i,j in candidates[:trials]:
        hi_order = [*range(s),s+i,*[a for a in range(s,n) if a!=s+i]]
        lo_order = [*range(s),s+j,*[a for a in range(s,k) if a!=s+j]]
        y = x[hi_order].copy()
        y[s] = .5*(x[s+i]+x[n+j])
        extra = x[[n+a for a in range(k-s) if a!=j]]
        yield es.pair_result(np.vstack((y,extra)),wh[hi_order],wl[lo_order],s+1)


def asymmetric_fit(up,lo,degree,seconds,seed,cap,on_result=None,trial_seconds=12,target=None):
    end = time.monotonic()+seconds
    domain = up["domain"]
    initial = exact_union(up,lo)
    separate = up["points"]+lo["points"]
    cap = min(cap,separate-1)
    print(f"Independent warm union {up['id']} + {lo['id']}: {separate} separate, "
          f"{es.pair_cost(initial)[0]} distinct evaluations",flush=True)
    best = None
    def accept(result):
        nonlocal best
        if result is None or es.pair_cost(result)[0]>cap:
            return False
        if best is not None and es.pair_cost(result)>=es.pair_cost(best):
            return False
        best=result
        if on_result is not None:
            on_result(best)
        return True

    def solve(start):
        x,wh,wl,s = es.pair_parts(start)
        if not (0<s<=len(wl)<len(wh) and len(x)<=cap) or time.monotonic()>=end:
            return None
        if es.valid_pair(domain,degree,*start):
            return start
        try:
            return es.PairSystem(domain,degree,len(wh),len(wl),
                                 min(end,time.monotonic()+trial_seconds),extra=len(wl)-s).solve(
                                     es.chart(domain,x),wh/wh.sum(),wl/wl.sum(),max_evaluations=450)
        except (MemoryError,ValueError,np.linalg.LinAlgError,es.interp.Unavailable):
            return None

    # Start with exact overlap; otherwise merge nearest cross-rule supports.
    # A caller's tighter cap may require multiple merges before the first fit.
    start=initial
    while es.pair_cost(start)[0]>cap and time.monotonic()<end:
        nxt=next(merge_starts(start),None)
        if nxt is None:
            break
        start=nxt
    accept(solve(start))
    if best is None:
        for alt in merge_starts(initial):
            while es.pair_cost(alt)[0]>cap:
                nxt=next(merge_starts(alt),None)
                if nxt is None:
                    break
                alt=nxt
            if accept(solve(alt)) or time.monotonic()>=end:
                break
    while best is not None and time.monotonic()<end and (target is None or es.pair_cost(best)[0]>target):
        improved=False
        for starts in (merge_starts(best),es.elimination_starts(best)):
            for candidate in starts:
                if time.monotonic()>=end:
                    break
                if es.pair_cost(candidate)>=es.pair_cost(best):
                    continue
                if accept(solve(candidate)):
                    improved=True
                    break
            if improved:
                break
        if not improved:
            break
    return best


@dataclass
class Orbit:
    point: np.ndarray
    stabilizer: tuple
    representatives: tuple
    mass: float


def affine_maps(domain, maps):
    import atlas_symmetry as sym
    dim=es.atlas.DIM[domain]
    dom=sym.LIKE.get(domain,domain)
    if dom in ("disk", *sym.AXIAL_DOMAINS):
        return [(np.asarray(g),np.zeros(dim)) for g in maps]
    z=np.zeros((1,dim))
    return [(sym.map_nodes(dom,g,np.eye(dim)).T-sym.map_nodes(dom,g,z).T,
             sym.map_nodes(dom,g,z)[0]) for g in maps]


def image(maps,point):
    return np.asarray([a@point+b for a,b in maps])


def orbit_from_point(maps, point, mass):
    ys=image(maps,point)
    stabilizer=tuple(i for i,y in enumerate(ys) if np.linalg.norm(y-point)<=MATCH_TOL)
    reps=[]
    for i,y in enumerate(ys):
        if not reps or np.min(np.linalg.norm(ys[reps]-y,axis=1))>MATCH_TOL:
            reps.append(i)
    return Orbit(point,stabilizer,tuple(reps),mass)


def extract_orbits(rule,maps,deadline=float("inf")):
    x=np.asarray(rule["nodes"])
    w=np.asarray(rule["weights"])
    tree=cKDTree(x)
    unused=set(range(len(x)))
    orbits=[]
    while unused:
        if time.monotonic()>=deadline:
            raise ValueError("orbit extraction deadline")
        i=min(unused)
        o=orbit_from_point(maps,x[i],0.)
        d,ids=tree.query(image(maps,x[i])[list(o.representatives)])
        if d.max()>MATCH_TOL or len(set(ids))!=len(ids) or not set(ids)<=unused:
            raise ValueError("unreliable physical symmetry orbit")
        if np.max(np.abs(w[ids]-w[i]))>MATCH_TOL*max(1.,abs(w[i])):
            raise ValueError("unequal orbit weights")
        unused.difference_update(ids)
        o.mass=float(w[ids].sum())
        orbits.append(o)
    return orbits


def orbit_merge_choices(high,low,maps,deadline=float("inf")):
    # Precompute each lower representative's fixed stratum only once.
    # Keep one nearest aligned representative per orbit pair.
    if len(high)*len(low)*256>es.workspace_budget_bytes():
        return []
    aligned=[]
    for b in low:
        if time.monotonic()>=deadline:
            return []
        strata={}
        for y in image(maps,b.point)[list(b.representatives)]:
            v=orbit_from_point(maps,y,b.mass)
            strata.setdefault(v.stabilizer,[]).append(v)
        aligned.append(strata)
    choices=[]
    for i,a in enumerate(high):
        if time.monotonic()>=deadline:
            break
        for j,b in enumerate(low):
            if len(a.representatives)!=len(b.representatives):
                continue
            candidates=aligned[j].get(a.stabilizer,())
            if candidates:
                v=min(candidates,key=lambda v:np.linalg.norm(a.point-v.point))
                choices.append((float(np.linalg.norm(a.point-v.point)),i,j,v))
    return sorted(choices,key=lambda v:v[:3])


def expand_orbit(domain,maps,o,p):
    point=es.map_nodes(domain,np.asarray(p).reshape(1,-1))[0]
    # The Reynolds projection onto the original stabilizer is affine. For
    # curved surfaces restore the radial/meridional constraint afterwards.
    q=image([maps[i] for i in o.stabilizer],point).mean(axis=0)
    if domain in ("sphere","sphere3","shell"):
        r=np.linalg.norm(q)
        if r<1e-15:
            raise ValueError("degenerate symmetric radial chart")
        q=q/r*(np.linalg.norm(point) if domain=="shell" else 1.)
    elif domain=="torus":
        rho=np.linalg.norm(q[:2])
        r=np.hypot(rho-2.,q[2])
        if rho<1e-15 or r<1e-15:
            raise ValueError("degenerate symmetric torus chart")
        q=np.r_[q[:2]/rho*(2+(rho-2)/r),q[2]/r]
    return image([maps[i] for i in o.representatives],q)


def symmetric_fit(up,lo,degree,seconds,seed,cap,on_result=None,trial_seconds=12,target=None):
    from embedded_symmetric_search import group_maps
    from symmetric_embedding import is_symmetric_embedded
    domain=up["domain"]
    end=time.monotonic()+seconds
    separate=up["points"]+lo["points"]
    cap=min(cap,separate-1)
    volume=es.atlas.VOL[domain]
    best=None
    for group in group_maps(up):
        if time.monotonic()>=end:
            break
        maps=affine_maps(domain,group)
        try:
            high=extract_orbits(up,maps,end)
            low=extract_orbits(lo,maps,end)
        except ValueError:
            continue
        choices=orbit_merge_choices(high,low,maps,end)
        # One or more whole orbit matches; exact overlaps first, then
        # nearest compatible unmatched representatives.
        pairs=[]
        used_h=set()
        used_l=set()
        for dist,i,j,aligned in choices:
            if dist<=MATCH_TOL and i not in used_h and j not in used_l:
                pairs.append((i,j,aligned))
                used_h.add(i)
                used_l.add(j)
        def layouts():
            if pairs:
                yield pairs
            for _,i,j,b in choices:
                if i not in used_h and j not in used_l:
                    yield [*pairs,(i,j,b)]
            # Progressively share additional disjoint nearest orbits.
            combined=pairs.copy()
            taken_h,taken_l=used_h.copy(),used_l.copy()
            for _,i,j,b in choices:
                if i not in taken_h and j not in taken_l:
                    combined.append((i,j,b))
                    taken_h.add(i)
                    taken_l.add(j)
                    if len(combined)>len(pairs)+1:
                        yield combined.copy()
        def solve(A,B,shared):
            H,K=len(A),len(B)
            if not shared:
                return None
            hi=[i for i,j,b in shared]
            li=[j for i,j,b in shared]
            if len(set(hi))!=len(hi) or len(set(li))!=len(li):
                return None
            A=[A[i] for i in hi]+[a for i,a in enumerate(A) if i not in hi]
            B=[b for i,j,b in shared]+[b for j,b in enumerate(B) if j not in li]
            S=len(shared)
            union=[Orbit(.5*(a.point+b.point),a.stabilizer,a.representatives,a.mass)
                   for a,b in zip(A[:S],B[:S])]+A[S:]+B[S:]
            sizes=[len(o.representatives) for o in union]
            n=sum(sizes[:H])
            k=sum(sizes[:S])+sum(sizes[H:])
            total=sum(sizes)
            if not (0<k<n and total<=cap and (best is None or total<=es.pair_cost(best)[0])):
                return None
            d=es.intrinsic_dimension(domain)
            offset=len(union)*d
            equations=es.interp.space_dimension(domain,degree)+es.interp.space_dimension(domain,degree-2)
            unknowns=offset+H+K
            if 8*(8*equations*unknowns+5*equations*total+3*min(equations,unknowns)**2)>es.workspace_budget_bytes():
                return None
            start=np.r_[es.chart(domain,np.asarray([o.point for o in union])).ravel(),
                        [o.mass/volume for o in A],[o.mass/volume for o in B]]
            lower_coord,upper_coord=(-np.inf,np.inf) if domain in es.GAUSSIAN else (es.EPS,1-es.EPS)
            bound=(np.r_[np.full(offset,lower_coord),np.zeros(H+K)],
                   np.r_[np.full(offset,upper_coord),np.full(H+K,np.inf)])
            cutoff=min(end,time.monotonic()+trial_seconds)
            def arrays(v):
                p=v[:offset].reshape(len(union),d)
                blocks=[expand_orbit(domain,maps,o,t) for o,t in zip(union,p)]
                x=np.vstack(blocks)
                wh=np.concatenate([np.full(sizes[i],v[offset+i]/sizes[i]) for i in range(H)])
                low_ids=[*range(S),*range(H,len(union))]
                wl=np.concatenate([np.full(sizes[i],v[offset+H+j]/sizes[i]) for j,i in enumerate(low_ids)])
                return x,wh,wl
            best_norm=float("inf")
            best_v=None
            def residual(v):
                nonlocal best_norm,best_v
                if time.monotonic()>=cutoff:
                    raise es.Deadline
                x,wh,wl=arrays(v)
                low_x=np.vstack((x[:sum(sizes[:S])],x[n:]))
                out=[]
                for p,y,w in ((degree,x[:n],wh),(degree-2,low_x,wl)):
                    if domain=="torus":
                        a,r=es.moment_system(domain,p,es.chart(domain,y))
                    else:
                        a=es.interp.evaluation_matrix(domain,p,y).T*np.sqrt(volume)
                        r=np.zeros(len(a))
                        r[0]=a[0,0]
                    out.extend(a@w-r)
                norm=np.max(np.abs(out))
                if norm<best_norm:
                    best_norm,best_v=norm,v.copy()
                return out
            try:
                least_squares(residual,start,bounds=bound,max_nfev=300,
                              ftol=1e-13,xtol=1e-13,gtol=1e-13)
            except es.Deadline:
                pass
            except (ValueError,MemoryError,np.linalg.LinAlgError,es.interp.Unavailable):
                return None
            if best_v is None or best_norm>es.atlas.RES_TOL:
                return None
            x,wh,wl=arrays(best_v)
            result=es.pair_result(x,wh*volume,wl*volume,sum(sizes[:S]))
            if not es.valid_pair(domain,degree,*result):
                return None
            record=es.candidate_record(domain,degree,result,None,"test",seed)
            if not is_symmetric_embedded(record):
                return None
            return result
        # Delete only complete exclusive orbits, then refit both systems.
        # Try nearest match first, retaining all original masses before any
        # optional orbit deletion.
        for layout in layouts():
            if time.monotonic()>=end or (best is not None and target is not None and es.pair_cost(best)[0]<=target):
                break
            r=solve(high,low,layout)
            if r is not None and (best is None or es.pair_cost(r)<es.pair_cost(best)):
                best=r
                if on_result is not None:
                    on_result(best)
        for layout in layouts():
            if time.monotonic()>=end or (best is not None and target is not None and es.pair_cost(best)[0]<=target):
                break
            for which,orbits in ((0,high),(1,low)):
                used={c[which] for c in layout}
                for idx in sorted(set(range(len(orbits)))-used,key=lambda i:orbits[i].mass):
                    if time.monotonic()>=end:
                        break
                    reduced=[a for i,a in enumerate(orbits) if i!=idx]
                    shifted=[(i-(which==0 and i>idx),j-(which==1 and j>idx),b) for i,j,b in layout]
                    r=solve(reduced if which==0 else high,reduced if which==1 else low,shifted)
                    if r is not None and (best is None or es.pair_cost(r)<es.pair_cost(best)):
                        best=r
                        if on_result is not None:
                            on_result(best)
    return best


def fit_sources(upper, lower, degree, seconds, seed=42, cap=None, symmetric=False,
                on_result=None, trial_seconds=12,target=None):
    up,lo=upper,lower
    if (up["domain"]!=lo["domain"] or up["degree"]<degree or lo["degree"]<degree-2
            or up["quality"]!="PI" or lo["quality"]!="PI"):
        return None
    if seconds<=0:
        return None
    if cap is None:
        cap=up["points"]+lo["points"]-1
    fit=symmetric_fit if symmetric else asymmetric_fit
    return fit(up,lo,degree,seconds,seed,cap,on_result,trial_seconds,target)


def search_catalog(rules,domain,degree,seconds,seed,cap,symmetric=False,on_result=None):
    from embedded_economy import working_choices
    choices=working_choices(rules,domain,degree,symmetric)
    if choices is None:
        return None
    up,lo=choices
    upper,lower=unpack_rule(up[1]),unpack_rule(lo[1])
    source=(up[0],upper,lo[0],lower)
    result=fit_sources(upper,lower,degree,seconds,seed,cap,symmetric,
                       (lambda r:on_result(r,source)) if on_result else None)
    return (result,source) if result is not None else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upper",type=Path,required=True)
    parser.add_argument("--lower",type=Path,required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--target",type=int,help="stop after a candidate with at most this many distinct evaluations")
    parser.add_argument("--warm-mass",type=float,help="legacy option, no artificial masses are added")
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--trial-seconds",type=float,default=12)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--symmetric",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    up,lo=load_rule(a.upper),load_rule(a.lower)
    from embedded_economy import working_limit
    limit=working_limit(es.ROOT/"rules",up["domain"],a.degree,a.symmetric)
    cap=up["points"]+lo["points"]-1
    if limit is not None:
        cap=min(cap,limit[0])
    source=(a.upper,up,a.lower,lo)
    cmd="python code/embedded_union_warm.py "+shlex.join(sys.argv[1:])
    a.out.mkdir(exist_ok=True,parents=True)
    def save(result):
        rec=es.candidate_record(up["domain"],a.degree,result,source,cmd,a.seed)
        if a.symmetric:
            rec["family"]="symmetric_embedded"
            rec["id"]=rec["id"].replace("-EMB","-SEMB")
        rec["reproduce"]["script"]="code/embedded_union_warm.py"
        write_rule(a.out/(rec["id"]+".json"),rec)
        print("FOUND",rec["id"],"K/U",es.pair_cost(result)[1],es.pair_cost(result)[0],flush=True)
    fit_sources(up,lo,a.degree,a.seconds,a.seed,cap,a.symmetric,save,a.trial_seconds,a.target)


if __name__=="__main__":
    main()
