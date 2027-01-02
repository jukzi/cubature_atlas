"""Exact algebraic certificates for selected regular spherical designs on S^3.

Certificates recognize complete configurations (all nodes are matched once),
check their exact normalized moments and bound their distance from supplied
decimals. Irrational physical weights are enclosed in verify_4d.radial_check.
"""
from fractions import Fraction as F
from itertools import permutations, product
import math

import numpy as np
from scipy.spatial import cKDTree
from verify_4d import radial_moment, sqrt_bounds, up


def signed_patterns(squares):
    """All signed permutations of sqrt(squares), stored as (sign, square)."""
    return sorted(set(tuple((s if a else 0, a) for s,a in zip(signs,p))
                      for p in set(permutations(squares))
                      for signs in product((-1,1), repeat=4)))


def interval_signed(sign, sq):
    lo, hi = sqrt_bounds(sq)
    if not sign:
        return F(0),F(0)
    return (lo,hi) if sign > 0 else (-hi,-lo)


def match_intervals(Xq, Wq, pts):
    """Bound max distance to the fixed, equiprobable exact rule, using a bijection."""
    if len(pts) != len(Xq):
        return None
    mids = np.array([[float((a+b)/2) for a,b in p] for p in pts])
    _, ix = cKDTree(mids).query(np.array(Xq, dtype=float),p=np.inf)
    if len(set(ix)) != len(pts):
        return None
    dev = max(max(abs(x-a),abs(x-b)) for row,j in zip(Xq,ix) for x,(a,b) in zip(row,pts[j]))
    dev = max([dev] + [abs(w - F(1,len(pts))) for w in Wq])
    if dev > F(1,10**12):
        return None
    return dict(proved=True,mode="exact-spherical-design",dist_exact=dev,dist=up(dev),pos=True,neg=False)


def signed_design(n, Xq, Wq, ks):
    sqs = [tuple([F(1,k)]*k+[F(0)]*(4-k)) for k in ks]
    pts = [p for sq in sqs for p in signed_patterns(sq)]
    if len(pts) != len(Xq):
        return None
    for a in product(range(0,n+1,2),repeat=4):
        if sum(a) > n:
            continue
        got=sum(math.prod(sq**(e//2) for (_,sq),e in zip(p,a)) for p in pts)/len(pts)
        if got!=radial_moment(a,True):
            return None
    return match_intervals(Xq,Wq,[[interval_signed(s,sq) for s,sq in p] for p in pts])


def simplex_design(n, Xq, Wq):
    # The five vertices are coefficients times columnwise square roots.
    rows = [(F(1),0,0,0),(-F(1,4),F(1,4),0,0),
            (-F(1,4),-F(1,12),1,0),
            (-F(1,4),-F(1,12),-F(1,2),1),
            (-F(1,4),-F(1,12),-F(1,2),-1)]
    factors = [F(1),F(15),F(5,6),F(5,8)]
    if len(Xq)!=5:
        return None
    if any(sum(v*v*t for v,t in zip(p,factors))!=1 for p in rows):
        return None
    for a in product(range(n+1),repeat=4):
        if sum(a)>n:
            continue
        r = sum(math.prod(v**e for v,e in zip(p,a)) for p in rows)/F(5)
        if any(e%2 for e in a):
            if r:
                return None
        elif r*math.prod(t**(e//2) for t,e in zip(factors,a))!=radial_moment(a,True):
            return None
    pts = [[interval_signed(1 if v>0 else -1 if v<0 else 0,v*v*t) for v,t in zip(p,factors)] for p in rows]
    return match_intervals(Xq,Wq,pts)


def quadratic_mul(a,b):
    return a[0]*b[0]+5*a[1]*b[1],a[0]*b[1]+a[1]*b[0]


def quadratic_pow(a,k):
    val=(F(1),F(0))
    for _ in range(k):
        val=quadratic_mul(val,a)
    return val


def cell600(n,Xq,Wq):
    if len(Xq)!=120:
        return None
    # Squared coordinates of the golden-ratio orbit, in Q(sqrt(5)).
    base=[(F(0),F(0)),(F(1,4),F(0)),(F(3,8),F(1,8)),(F(3,8),-F(1,8))]
    unsign=[]
    for p in permutations(range(4)):
        if sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))%2==0:
            unsign.append(tuple(base[i] for i in p))
    groups=[(p,8) for p in unsign]
    for k in (1,4):
        sqs=set(permutations([F(1,k)]*k+[F(0)]*(4-k)))
        groups.extend((tuple((s,F(0)) for s in sq),2**k) for sq in sqs)
    if any(sum(x[0] for x in p)!=1 or sum(x[1] for x in p)!=0 for p,_ in groups):
        return None
    for a in product(range(0,n+1,2),repeat=4):
        if sum(a)>n:
            continue
        summ=[F(0),F(0)]
        for p,m in groups:
            val=(F(1),F(0))
            for v,e in zip(p,a):
                val=quadratic_mul(val,quadratic_pow(v,e//2))
            summ[0]+=m*val[0]
            summ[1]+=m*val[1]
        if summ[0]/120!=radial_moment(a,True) or summ[1]!=0:
            return None
    sqrt5=sqrt_bounds(F(5))
    pts=[]
    for p,m in groups:
        nonzero=[i for i,v in enumerate(p) if v!=(0,0)]
        for signs in product((-1,1),repeat=len(nonzero)):
            row=[(F(0),F(0))]*4
            for i,sign in zip(nonzero,signs):
                a,b=p[i]
                lo,hi=sorted(a+b*t for t in sqrt5)
                c,d=sqrt_bounds(lo)[0],sqrt_bounds(hi)[1]
                row[i]=(c,d) if sign>0 else (-d,-c)
            pts.append(row)
    return match_intervals(Xq,Wq,pts)


def polygon_design(n, Xq, Wq):
    """p > n regular polygons integrate trigonometric polynomials exactly.
    Verify their circle-average moments over all planes in Q(sqrt(d)).
    """
    if len(Xq)==20 and n<=4:
        d=3
        k=5
        a=(F(0),F(1,3))
        z=(F(0),F(0))
        one=(F(1),F(0))
        neg=(F(0),-F(1,3))
        planes=[
            ([one,z,z,z],[z,a,a,a]),([z,one,z,z],[a,z,a,neg]),
            ([z,z,one,z],[a,neg,z,a]),([z,z,z,one],[a,a,neg,z])]
    elif len(Xq)==42 and n<=6:
        d=2
        k=7
        a=(F(0),F(1,2))
        b=(F(0),-F(1,2))
        h=(F(1,2),F(0))
        j=(-F(1,2),F(0))
        z=(F(0),F(0))
        one=(F(1),F(0))
        planes=[([one,z,z,z],[z,one,z,z]),([z,z,one,z],[z,z,z,one]),
                ([a,z,j,h],[z,a,j,j]),([j,h,a,z],[j,j,z,a]),
                ([b,z,j,j],[z,b,h,j]),([j,j,b,z],[h,j,z,b])]
    else:
        return None

    def add(a,b):
        return a[0]+b[0],a[1]+b[1]

    def mul(a,b):
        return a[0]*b[0]+d*a[1]*b[1],a[0]*b[1]+a[1]*b[0]

    for u,v in planes:
        for x,y,target in ((u,u,1),(u,v,0),(v,v,1)):
            total=z
            for i,j in zip(x,y):
                total=add(total,mul(i,j))
            if total!=(target,0):
                return None

    def circle_moment(i,j):
        if i%2 or j%2:
            return F(0)
        return F(math.prod(range(1,i,2))*math.prod(range(1,j,2)),math.prod(range(2,i+j+2,2)))

    for a in product(range(n+1),repeat=4):
        if sum(a)>n:
            continue
        total=z
        for u,v in planes:
            poly=[one]
            for i,e in enumerate(a):
                for _ in range(e):
                    nxt=[z]*(len(poly)+1)
                    for j,coeff in enumerate(poly):
                        nxt[j]=add(nxt[j],mul(coeff,u[i]))
                        nxt[j+1]=add(nxt[j+1],mul(coeff,v[i]))
                    poly=nxt
            for j,c in enumerate(poly):
                total=add(total,mul(c,(circle_moment(sum(a)-j,j),F(0))))
        if total!=(len(planes)*radial_moment(a,True),0):
            return None

    # Rigorous trigonometric enclosures using the alternating-series pi
    # interval and Taylor's remainder |x|^m/m! (all derivatives <= 1).
    from verify_4d import arctan_bounds
    A,B=arctan_bounds(5),arctan_bounds(239)
    pi_lo,pi_hi=16*A[0]-4*B[1],16*A[1]-4*B[0]
    # Rational decimal enclosure avoids enormous denominators in powers.
    scale=10**42
    pi_lo=F((pi_lo*scale).__floor__(),scale)
    pi_hi=F((pi_hi*scale).__ceil__(),scale)
    root=sqrt_bounds(F(d))

    def coeff_interval(c):
        return tuple(sorted(c[0]+c[1]*r for r in root))

    def times(a,b):
        v=[x*y for x in a for y in b]
        return min(v),max(v)

    trig=[]
    for j in range(k):
        x=F(j,k)*(pi_lo+pi_hi)
        err=F(j,k)*(pi_hi-pi_lo)+abs(x)**80/math.factorial(80)
        cos=sum(F((-1)**i,math.factorial(2*i))*x**(2*i) for i in range(40))
        sin=sum(F((-1)**i,math.factorial(2*i+1))*x**(2*i+1) for i in range(40))
        trig.append(((cos-err,cos+err),(sin-err,sin+err)))
    pts=[]
    for u,v in planes:
        for c,s in trig:
            row=[]
            for a,b in zip(u,v):
                ca=times(c,coeff_interval(a))
                sb=times(s,coeff_interval(b))
                row.append((ca[0]+sb[0],ca[1]+sb[1]))
            pts.append(row)
    return match_intervals(Xq,Wq,pts)


def prove_design(n, Xq, Wq):
    # A signed-permutation algebraic formula can have a singular free-node
    # Jacobian. Try its exact, fully matched configuration before numerical
    # proofs; this never depends on which literature family supplies it.
    if len(Xq) == len(Wq) == 384 and min(Wq) < 0:
        from sphere3_stoyanova import prove_stoyanova
        result = prove_stoyanova(n, Xq, Wq)
        if result is not None:
            return result
    # Recognize regular Hopf-fiber products before dense S3 proofs.
    # The original S2 interval proof and an all-node enclosure are required.
    from sphere3_hopf_proof import prove_hopf
    hopf = prove_hopf(n, Xq, Wq)
    if hopf is not None:
        return hopf
    # For fully matched signed-permutation starts the invariant fixed-node
    # problem may be square even when the unrestricted dense system is huge.
    if n >= 12:
        from sphere3_signed_permutation_proof import prove_signed_permutations
        result = prove_signed_permutations(n, Xq, Wq)
        if result is not None:
            return result
    # Non-template published configurations: exact products and group
    # invariant existence certificates. No dependence on source metadata.
    from sphere3_ring46 import prove_ring46
    from sphere3_octa_cyclic import prove_octa_cyclic
    from sphere3_tetrahedral import prove_tetrahedral
    for verifier in (prove_ring46, prove_octa_cyclic):
        result = verifier(n, Xq, Wq)
        if result is not None:
            return result
    # Every prototype has exact unit norm by construction. Full sign symmetry
    # cancels every monomial with an odd component.
    if len(Xq)==2 and n<=1:
        pts=[[(F(s),F(s))]+[(F(0),F(0))]*3 for s in (1,-1)]
        out=match_intervals(Xq,Wq,pts)
        if out is not None:
            return out
    if n >= 12:
        from sphere3_icosahedral import prove_quadratic_group
        from sphere3_cyclic_group import prove_cyclic_product
        for verifier in (prove_cyclic_product, prove_quadratic_group):
            result = verifier(n, Xq, Wq)
            if result is not None:
                return result
    for verifier in (simplex_design,cell600,polygon_design):
        out=verifier(n,Xq,Wq)
        if out is not None:
            return out
    # For larger non-template rules, exploit exact rational group orbits
    # before trying the signed regular-pattern templates of small sizes.
    if n >= 8:
        result = prove_tetrahedral(n, Xq, Wq)
        if result is not None:
            return result
    for ks in [(1,), (2,), (3,), (4,), (1,4), (1,2,4)]:
        result=signed_design(n,Xq,Wq,ks)
        if result is not None:
            return result
    from sphere3_antipodal_proof import prove_antipodal
    out = prove_antipodal(n, Xq, Wq)
    if out.get("proved"):
        return out
    from sphere3_free_proof import prove_free
    free = prove_free(n, Xq, Wq)
    if free.get("proved"):
        return free
    from sphere3_interpolatory_proof import prove_interpolatory
    result = prove_interpolatory(n, Xq, Wq)
    if result is not None:
        return result
    from sphere3_antipodal_proof import prove_equal_free
    result = prove_equal_free(n, Xq, Wq)
    if result.get("proved"):
        return result
    # Fixed equal weights admit a complete orthogonal basis in Hopf
    # coordinates, with three exact chart variables per node. In particular
    # this avoids the old dense Cartesian norm-equation workspace limit.
    from sphere3_equal_free_hopf import prove_equal_hopf
    try:
        orthogonal = prove_equal_hopf(n, Xq, Wq)
    except (ArithmeticError, ValueError):
        return result
    if orthogonal.get("proved"):
        return orthogonal
    if orthogonal.get("reason") not in ("not an equal-weight candidate", "unequal weights"):
        return orthogonal
    return out

