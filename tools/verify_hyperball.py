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


def prove_radial(n,Xq,Wq):
    # Radau radial rule: center (mass 1/9) and one 24-cell shell
    # at squared radius 3/4 (mass 8/9). All moments checked explicitly.
    return match_radial(n,Xq,Wq,[(0,F(0),F(1,9)),(2,F(3,4),F(8,9))])
