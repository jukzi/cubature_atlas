"""Exact certificates for selected radial-product cubature rules on B^4."""
from fractions import Fraction as F
from itertools import product
import math
import numpy as np
from scipy.spatial import cKDTree
from verify_4d import radial_moment, sqrt_bounds, up
from verify_sphere3 import signed_patterns, interval_signed


def match_radial(n, Xq, Wq, shells):
    """Shells: (k, r^2, normalized mass), where each node has k equal
    nonzero squared coordinates r^2/k; k=0 denotes the origin."""
    points=[]
    for k,r2,mass in shells:
        squares=[r2/k]*k+[F(0)]*(4-k) if k else [F(0)]*4
        if sum(squares)>=1 or mass<=0:
            return None
        orbit=signed_patterns(squares)
        points.extend((p,mass/len(orbit)) for p in orbit)
    if len(points)!=len(Xq):
        return None
    for a in product(range(0,n+1,2),repeat=4):
        if sum(a)>n:
            continue
        got=sum(w*math.prod(sq**(e//2) for (_,sq),e in zip(p,a)) for p,w in points)
        if got!=radial_moment(a,False):
            return None
    pts=[[interval_signed(s,sq) for s,sq in p] for p,_ in points]
    mids=np.array([[float((a+b)/2) for a,b in p] for p in pts])
    _,ix=cKDTree(mids).query(np.array(Xq,dtype=float),p=np.inf)
    if len(set(ix))!=len(pts):
        return None
    d=max(max(abs(x-a),abs(x-b)) for row,j in zip(Xq,ix) for x,(a,b) in zip(row,pts[j]))
    d=max([d]+[abs(w-points[j][1]) for w,j in zip(Wq,ix)])
    if d>F(1,10**12):
        return None
    return dict(proved=True,mode="exact-radial-product",dist_exact=d,dist=up(d),pos=True,neg=False)


def prove_vanzandt_quartic(Xq,Wq):
    """Van Zandt 15-point rule: coordinates in Q(sqrt(2),sqrt(3)).

    Recover exactly the published radicals 0, +/-sqrt(2)/4,
    +/-sqrt(6)/4, +/-sqrt(2)/2 and normalized weights 1/9,1/27.
    This is only an algebraic witness: the stored source numbers are
    unchanged. Verify every monomial, odd and mixed moments included,
    in the independent basis 1,sqrt(2),sqrt(3),sqrt(6).
    """
    if len(Xq)!=15 or len(Wq)!=15:
        return None
    tol=F(1,10**12)
    values=[(F(0),0,F(0),(F(0),F(0)))]
    for square,coef,flags in [(F(1,8),F(1,4),1),(F(3,8),F(1,4),3),(F(1,2),F(1,2),1)]:
        for sign in (-1,1):
            values.append((sign*coef,flags,square,interval_signed(sign,square)))
    pts=[]; weights=[]; d=F(0)
    for row,w in zip(Xq,Wq):
        node=[]
        for x in row:
            candidates=[(coef,flags,square,max(abs(x-lo),abs(x-hi)))
                        for coef,flags,square,(lo,hi) in values
                        if max(abs(x-lo),abs(x-hi))<=tol]
            if len(candidates)!=1:
                return None
            coef,flags,square,dist=candidates[0]
            node.append((coef,flags,square));d=max(d,dist)
        if sum(square for _,_,square in node)>1:
            return None
        wc=[v for v in (F(1,9),F(1,27)) if abs(w-v)<=tol]
        if len(wc)!=1:
            return None
        pts.append(tuple(node));weights.append(wc[0]);d=max(d,abs(w-wc[0]))
    if len(set(pts))!=15:
        return None
    for a in product(range(5),repeat=4):
        if sum(a)>4:
            continue
        coefficients=[F(0)]*4
        for p,w in zip(pts,weights):
            r2=sum(e for (_,flags,_),e in zip(p,a) if flags&1)
            r3=sum(e for (_,flags,_),e in zip(p,a) if flags&2)
            coef=w*math.prod(c**e for (c,_,_),e in zip(p,a))*2**(r2//2)*3**(r3//2)
            coefficients[(r2%2)+2*(r3%2)]+=coef
        if coefficients!=[radial_moment(a,False),F(0),F(0),F(0)]:
            return None
    return dict(proved=True,mode="exact-vanzandt-radicals",dist_exact=d,dist=up(d),pos=True,neg=False)


def prove_radial(n,Xq,Wq):
    # Radau radial rule: center (mass 1/9) and one 24-cell shell
    # at squared radius 3/4 (mass 8/9). All moments checked explicitly.
    existing=match_radial(n,Xq,Wq,[(0,F(0),F(1,9)),(2,F(3,4),F(8,9))])
    return existing or (prove_vanzandt_quartic(Xq,Wq) if n==4 else None)
