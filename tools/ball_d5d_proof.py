"""Exact degree-nine, 48-node positive ball witness with D5d symmetry.

Four positive-height pentagons and their antipodes, plus four axial pairs.
All invariant moments are proved by rational identities.  Algebraic node
and weight intervals use rational arithmetic and directed dyadic square
roots; a bijective matching proves the stored rule lies near this witness.
The stored *decimal* moments are checked independently, including every
non-invariant monomial.  No numerical rank or approximate symmetry is used.
"""
from fractions import Fraction as F
from math import comb, isqrt

from verify_sphere import PI_FR

MODE = "ball-d5d-algebraic"
# A fixed construction, not a heuristic fit tolerance. Only this witness is
# recognized, and all stored coordinates and weights must match bijectively.
MATCH = F(1, 10**12)
BITS = 160


class Interval:
    """Closed intervals with rational endpoints and directed square roots."""
    def __init__(self, lo, hi=None):
        self.lo = F(lo)
        self.hi = F(lo if hi is None else hi)
        if self.lo > self.hi:
            raise ArithmeticError("reversed interval")

    def __add__(self, other):
        other = as_interval(other)
        return Interval(self.lo+other.lo, self.hi+other.hi)
    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + -as_interval(other)

    def __rsub__(self, other):
        return as_interval(other) + -self

    def __mul__(self, other):
        other = as_interval(other)
        products = (self.lo*other.lo,self.lo*other.hi,self.hi*other.lo,self.hi*other.hi)
        return Interval(min(products),max(products))
    __rmul__ = __mul__

    def __truediv__(self, other):
        other=as_interval(other)
        if other.lo <= 0 <= other.hi:
            raise ArithmeticError("division by zero interval")
        return self*Interval(1/other.hi,1/other.lo)

    def sqrt(self):
        if self.lo < 0:
            raise ArithmeticError("negative square-root interval")
        scale=1 << BITS
        def lower(x):
            return isqrt((x.numerator * scale**2)//x.denominator)
        return Interval(F(lower(self.lo),scale),F(lower(self.hi)+1,scale))

    def error(self, x):
        return max(abs(self.lo-x),abs(self.hi-x))

    def mid(self):
        return (self.lo+self.hi)/2


def as_interval(x):
    return x if isinstance(x,Interval) else Interval(x)


# Exact Q(sqrt(5)) arithmetic for the angular identities. No approximate
# radicals enter the invariant moment checks.
def qadd(a,b):
    return a[0]+b[0],a[1]+b[1]


def qmul(a,b):
    return a[0]*b[0]+5*a[1]*b[1],a[0]*b[1]+a[1]*b[0]


def qpow(a,n):
    r=(F(1),F(0))
    for _ in range(n):
        r=qmul(r,a)
    return r


def qsum(a):
    r=(F(0),F(0))
    for x in a:
        r=qadd(r,x)
    return r


def moment(a,b):
    """E[z^(2a)(x*x+y*y)^b], disk slice followed by exact z integration."""
    return sum((F(3*(-1)**k*comb(b+1,k),2*(b+1)*(2*(a+k)+1))
                for k in range(b+2)),F(0))


def axial_weights(nodes,m):
    """Solve exact Vandermonde equations by integrating Lagrange basis."""
    weights=[]
    for i,t in enumerate(nodes):
        p=[F(1)]
        den=F(1)
        for j,s in enumerate(nodes):
            if i==j:
                continue
            q=[F(0)]*(len(p)+1)
            for k,c in enumerate(p):
                q[k]-=s*c
                q[k+1]+=c
            p=q
            den*=t-s
        weights.append(sum(c*m[k] for k,c in enumerate(p))/den)
    return weights


def parameters():
    """Exact radial moments and remaining axial quadrature."""
    t3=F(9,11)
    B=[F(3,28)*t3**(k-3) for k in range(5)]
    A=[F(5287,11340),F(529,2268),F(5,36),F(25,252),F(25,308)]
    # For the two vertex shells, t± are the roots of t²-S*t+P.
    S,P=F(162,121),F(45,121)
    if any(A[k]!=S*A[k-1]-P*A[k-2] for k in range(2,5)):
        raise ArithmeticError("vertex radial recurrence")
    zf=[(F(1,3),F(2,15)),(F(1,3),F(-2,15))]
    rf=[(1-z[0],-z[1]) for z in zf]
    M=[]
    # C5 and central inversion preserve only w^m wbar^l z^j with
    # m-l divisible by 5 and even total degree. Reflection kills imaginary
    # terms. Up to degree 9 these are precisely the 15 radial/axial rows
    # and three real fifth-harmonic rows checked here.
    for a in range(5):
        for b in range(5-a):
            k=a+b
            face=qsum(qmul(qpow(r,b),qpow(z,a)) for r,z in zip(rf,zf))
            v=A[k]*F(4,5)**b*F(1,5)**a
            val=qadd((v,F(0)),qmul((B[k],F(0)),face))
            if val[1]:
                raise ArithmeticError("nonrational moment")
            if b==0:
                M.append(moment(a,b)-val[0])
            elif val[0]!=moment(a,b):
                raise ArithmeticError("radial/axial moment mismatch")

    # sqrt(rf*zf)=(sqrt(5)±1)/(3sqrt(5))=(1/3,±1/15) in Q(sqrt(5)).
    # Verify both squares exactly, and positivity follows from sqrt(5)<3.
    sq=[(F(1,3),F(1,15)),(F(1,3),F(-1,15))]
    for r,z,s in zip(rf,zf,sq):
        if qmul(s,s)!=qmul(r,z):
            raise ArithmeticError("face angular square root")
    for a,b in ((0,0),(0,1),(1,0)):
        k=3+a+b
        face=qsum(qmul(s,qmul(qpow(r,2+b),qpow(z,a)))
                  for r,z,s in zip(rf,zf,sq))
        vertex=F(32,125)*F(4,5)**b*F(1,5)**a
        if qmul((B[k],F(0)),face)!=(A[k]*vertex,F(0)):
            raise ArithmeticError("fifth harmonic moment mismatch")

    # Three fixed rational squared axial radii. The fourth is determined
    # by the degree-four vanishing polynomial, then Lagrange weights
    # satisfy all five moments. This avoids an unnecessary nonlinear proof.
    t=[F(1,1000),F(1,125),F(2,5)]
    a,b,c=t
    s=a+b+c; p=a*b+a*c+b*c; q=a*b*c
    t.append((M[4]-s*M[3]+p*M[2]-q*M[1])/(M[3]-s*M[2]+p*M[1]-q*M[0]))
    w=axial_weights(t,M)
    if len(set(t))!=4 or not all(0<x<1 for x in t) or not all(x>0 for x in w):
        raise ArithmeticError("invalid axial quadrature")
    if any(sum(wj*tj**k for tj,wj in zip(t,w))!=M[k] for k in range(5)):
        raise ArithmeticError("axial moment mismatch")
    return A,B,t3,t,w


def witness():
    """48 interval tuples (coordinate triple, physical weight)."""
    A,B,t3,t,w=parameters()
    q5=Interval(5).sqrt()
    q31=Interval(31).sqrt()
    ts=[(81+6*q31)/121,(81-6*q31)/121]
    masses=[(A[1]-A[0]*ts[1])/(ts[0]-ts[1]),
            (A[0]*ts[0]-A[1])/(ts[0]-ts[1])]
    # The explicit radicals are the same roots used in the recurrence:
    # (81±6√31)/121, sum 162/121, product (81²-36*31)/121²=45/121.
    if F(81**2-36*31,121**2)!=F(45,121):
        raise ArithmeticError("radial witness roots")
    vol=Interval(*PI_FR)*F(4,3)
    c36=(1+q5)/4; c72=(q5-1)/4
    s36=(1-c36*c36).sqrt(); s72=(1-c72*c72).sqrt(); O=Interval(0); I=Interval(1)
    # Exact roots of unity of order ten, from cos(π/5) and cos(2π/5).
    # Opposite signs of cos(5 phi) for even and odd indices.
    angles=[(I,O),(c36,s36),(c72,s72),(-c72,s72),(-c36,s36),
            (-I,O),(-c36,-s36),(-c72,-s72),(c72,-s72),(c36,-s36)]
    rings=[(ts[0],Interval(F(1,5)),masses[0],0),
           (ts[1],Interval(F(1,5)),masses[1],0),
           (Interval(t3),F(1,3)+q5*F(2,15),Interval(B[0]),1),
           (Interval(t3),F(1,3)-q5*F(2,15),Interval(B[0]),1)]
    points=[]
    for t0,zz,m,phase in rings:
        if t0.lo<=0 or t0.hi>=1 or m.lo<=0:
            raise ArithmeticError("non-PI shell")
        r=(t0*(1-zz)).sqrt(); z=(t0*zz).sqrt(); mass=m*vol/10
        for c,s in angles[phase::2]:
            p=(r*c,r*s,z)
            points += [(p,mass),(tuple(-v for v in p),mass)]
    for tj,wj in zip(t,w):
        z=Interval(tj).sqrt(); mass=vol*wj/2
        points += [((O,O,z),mass),((O,O,-z),mass)]
    if len(points)!=48:
        raise ArithmeticError("wrong witness size")
    # Prove distinct points and strictly interior coordinates independently
    # of matching. A pair is distinct if a coordinate interval is disjoint.
    for i,(p,mass) in enumerate(points):
        if mass.lo<=0 or sum(max(abs(x.lo),abs(x.hi))**2 for x in p)>=1:
            raise ArithmeticError("witness not strictly PI")
        for q,_ in points[:i]:
            if not any(a.hi<b.lo or b.hi<a.lo for a,b in zip(p,q)):
                raise ArithmeticError("witness points not distinct")
    return points


def prove(n,Xq,Wq):
    """Return rigorous (stored, existence), or None for a nonmatching rule."""
    if n!=9 or len(Xq)!=48 or len(Wq)!=48 or any(len(p)!=3 for p in Xq):
        return None
    if not all(w>0 for w in Wq) or not all(sum(x*x for x in p)<1 for p in Xq):
        return None
    points=witness()
    used=set()
    dist=F(0)
    # Exact rational matching independent of storage order. The L1 node
    # distance bounds Euclidean displacement. Both coordinate and weight
    # displacement must be genuinely small.
    for p,w in zip(Xq,Wq):
        matches=[]
        for i,(q,v) in enumerate(points):
            if i in used:
                continue
            dx=sum(x.error(a) for x,a in zip(q,p))
            dw=v.error(w)
            if dx<=MATCH and dw<=MATCH:
                matches.append((i,max(dx,dw)))
        if len(matches)!=1:
            return None
        i,d=matches[0]
        used.add(i); dist=max(dist,d)

    # Independent exact check of all *stored* decimal monomial moments,
    # including odd/non-invariant moments, using the existing volume bounds.
    from ball_proof import moments, RES_TOL
    from verify_rigorous import frac_hi
    vol=Interval(*PI_FR)*F(4,3)
    powers=[[[x**k for k in range(n+1)] for x in p] for p in Xq]
    res=F(0)
    for (a,b,c),target in moments(n):
        actual=sum(w*p[0][a]*p[1][b]*p[2][c] for p,w in zip(powers,Wq))
        res=max(res,(vol*target).error(actual)/vol.lo)
    margin=1-Interval(max(sum(x*x for x in p) for p in Xq)).sqrt().hi
    bound=frac_hi(res)
    stored=dict(res_bound=bound,res_ok=bound<=RES_TOL,margin_exact=float(margin),
                minw_exact=float(min(Wq)),quality_exact="PI")
    exist=dict(proved=True,mode=MODE,dist=frac_hi(dist),pos=True,neg=False,
               inside=True,outside=False,weights_proved="P",quality_proved="PI")
    return stored,exist
