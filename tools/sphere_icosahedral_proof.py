"""Existence proof for a canonical proper-icosahedral 12+60 orbit on S^2.

The 60 rotations are proved exactly in Q(sqrt(5)) by their action on oriented
edges of the twelve unnormalized vertices. Trace counts give the harmonic
invariant dimensions via exact characters. Through degree 14 only l=0,6,10,12
have invariant harmonics (one each). For these degrees the sum of zonal
Legendre harmonics about every vertex spans the invariant, since it is nonzero
at a vertex. Thus just four equations suffice for two weights and two chart
coordinates. No published algebraic weights or representative are assumed.
An outward-rounded Krawczyk inclusion proves existence; all 72 orbit images
are matched bijectively to the supplied stored decimals.
"""
import math
from fractions import Fraction
from itertools import product
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
import verify_rigorous as vr

MODE = "sphere-icosahedral"


class Q:
    """Exact a+b sqrt(5)."""
    __slots__ = ("a", "b")

    def __init__(self,a=0,b=0):
        self.a = Fraction(a)
        self.b = Fraction(b)

    def coefficients(self):
        return self.a,self.b

    def __hash__(self):
        return hash(self.coefficients())

    def __eq__(self,o):
        o = o if isinstance(o,Q) else Q(o)
        return self.coefficients()==o.coefficients()

    def __add__(self,o):
        o = o if isinstance(o,Q) else Q(o)
        return Q(self.a+o.a,self.b+o.b)

    __radd__ = __add__

    def __neg__(self):
        return Q(-self.a,-self.b)

    def __sub__(self,o):
        return self+(-o)

    def __rsub__(self,o):
        return (-self)+o

    def __mul__(self,o):
        o = o if isinstance(o,Q) else Q(o)
        return Q(self.a*o.a+5*self.b*o.b,self.a*o.b+self.b*o.a)

    __rmul__ = __mul__

    def __truediv__(self,o):
        o = o if isinstance(o,Q) else Q(o)
        den = o.a*o.a-5*o.b*o.b
        return self*Q(o.a/den,-o.b/den)

    def interval(self):
        # Integer sqrt bound, no reliance on a floating radical.
        den = 1 << 120
        root = math.isqrt(5*den*den)
        a,b = Fraction(root,den),Fraction(root+1,den)
        lo,hi = sorted((self.a+self.b*a,self.a+self.b*b))
        return vr.frac_lo(lo),vr.frac_hi(hi)


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def cross(a,b):
    return tuple(a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3] for i in range(3))


def transpose(A):
    return tuple(zip(*A))


def mm(A,B):
    return tuple(tuple(dot(a,b) for b in transpose(B)) for a in A)


def frame(v,u):
    return transpose((v,u,cross(v,u)))


def inv(A):
    a,b,c = transpose(A)
    d = dot(a,cross(b,c))
    return tuple(tuple(x/d for x in r) for r in (cross(b,c),cross(c,a),cross(a,b)))


@lru_cache(maxsize=1)
def group():
    phi = (Q(1)+Q(0,1))/2
    vertices = set()
    for a,b in product((-1,1),repeat=2):
        v = (Q(0),Q(a),phi*b)
        for k in range(3):
            vertices.add(v[k:]+v[:k])
    V = tuple(sorted(vertices,key=lambda v:tuple(c.coefficients() for c in v)))
    ref = inv(frame((Q(0),Q(1),phi),(Q(0),Q(-1),phi)))
    rotations = set()
    I = tuple(tuple(Q(i==j) for j in range(3)) for i in range(3))
    for v,u in product(V,repeat=2):
        if dot(v,u)!=phi:
            continue
        G = mm(frame(v,u),ref)
        if mm(transpose(G),G)!=I:
            raise ArithmeticError("icosahedral rotation is not orthogonal")
        cols = transpose(G)
        if dot(cols[0],cross(cols[1],cols[2]))!=1:
            raise ArithmeticError("icosahedral rotation is not proper")
        if {tuple(dot(r,p) for r in G) for p in V}!=vertices:
            raise ArithmeticError("icosahedral rotation does not permute the vertices")
        rotations.add(G)
    if len(V)!=12 or len(rotations)!=60:
        raise ArithmeticError("incomplete icosahedral vertex or rotation set")
    # All proper rotations of this vertex set are determined by an oriented
    # edge image, hence this exhaustive list is closed under composition.
    G = tuple(sorted(rotations,key=lambda g:tuple(c.coefficients() for r in g for c in r)))
    counts = {}
    for g in G:
        tr = sum(g[i][i] for i in range(3))
        counts[tr] = counts.get(tr,0)+1
    if counts!={Q(3):1,Q(-1):15,Q(0):20,phi:12,1-phi:12}:
        raise ArithmeticError("incorrect icosahedral trace counts")
    # Character of degree l on SO(3): 1+2 sum cos(j theta).
    dims = []
    for l in range(15):
        total = Q()
        for tr,count in counts.items():
            t = tr-1
            prev,cur = Q(2),t
            chi = Q(1)
            for _ in range(l):
                chi += cur
                prev,cur = cur,t*cur-prev
            total += count*chi
        d = total/60
        if d.b!=0 or d.a.denominator!=1:
            raise ArithmeticError("nonintegral harmonic invariant dimension")
        dims.append(int(d.a))
    if dims!=[int(l in (0,6,10,12)) for l in range(15)]:
        raise ArithmeticError("unexpected icosahedral harmonic invariant dimensions")
    # At a vertex the other normalized dot products are -1, +/-1/sqrt(5).
    # Verify the invariant zonal harmonic sum is nonzero exactly.
    x = Q(0,Fraction(1,5))
    p = [Q(1),x]
    for k in range(1,12):
        p.append(((2*k+1)*x*p[k]-k*p[k-1])/(k+1))
    vals = [Q(2)+10*p[l] for l in (6,10,12)]
    if vals!=[Q(Fraction(132,25)),Q(Fraction(988,625)),Q(Fraction(12852,3125))]:
        raise ArithmeticError("nonzero invariant zonal harmonic constants not certified")
    return V,G,tuple(v.a for v in vals)


def add(a,b):
    return vr.dn(a[0]+b[0]),vr.up(a[1]+b[1])


def neg(a):
    return -a[1],-a[0]


def sub(a,b):
    return add(a,neg(b))


def mul(a,b):
    return vr.iv_mul(*a,*b)


def div(a,b):
    if b[0]<=0<=b[1]:
        raise ArithmeticError("zero in denominator interval")
    return mul(a,(vr.dn(1/b[1]),vr.up(1/b[0])))


def const(x):
    return vr.frac_lo(Fraction(x)),vr.frac_hi(Fraction(x))


def scale(a,x):
    return mul(a,const(x))


def isum(xs):
    a = (0.,0.)
    for b in xs:
        a = add(a,b)
    return a


def sqrt(a):
    if a[0]<=0:
        raise ArithmeticError("nonpositive square root interval")
    return vr.dn(math.sqrt(a[0])),vr.up(math.sqrt(a[1]))


def midpoint(a):
    return .5*a[0]+.5*a[1]


def idot(a,b):
    return isum(mul(x,y) for x,y in zip(a,b))


def unit(a):
    r = sqrt(idot(a,a))
    return [div(x,r) for x in a],r


def legendre(t,n):
    p = [(1.,1.),t]
    d = [(0.,0.),(1.,1.)]
    for k in range(1,n):
        p.append(scale(sub(scale(mul(t,p[k]),2*k+1),scale(p[k-1],k)),Fraction(1,k+1)))
        d.append(scale(sub(scale(add(p[k],mul(t,d[k])),2*k+1),scale(d[k-1],k)),Fraction(1,k+1)))
    return p,d


def normalized_vertices(V):
    return [unit([v.interval() for v in p])[0] for p in V]


def system(u,base,axes,V,values):
    """Interval residual and analytical chart Jacobian for four equations."""
    from verify_sphere import PI_FR
    w0,w1,t,s = u
    q = list(base)
    q[axes[0]] = add(q[axes[0]],t)
    q[axes[1]] = add(q[axes[1]],s)
    p,r = unit(q)
    tangent = [[div(sub(const(int(a==b)),mul(p[a],p[b])),r) for a in range(3)] for b in axes]
    pi = (vr.frac_lo(4*PI_FR[0]),vr.frac_hi(4*PI_FR[1]))
    F = [sub(add(scale(w0,12),scale(w1,60)),pi)]
    J = [[const(12),const(60),const(0),const(0)]]
    all_p = [legendre(idot(v,p),12) for v in V]
    for l,k in zip((6,10,12),values):
        total = isum(a[0][l] for a in all_p)
        deriv = [isum(mul(a[1][l],idot(v,tan)) for a,v in zip(all_p,V)) for tan in tangent]
        F.append(add(scale(w0,12*k),scale(mul(w1,total),60)))
        J.append([const(12*k),scale(total,60),scale(mul(w1,deriv[0]),60),scale(mul(w1,deriv[1]),60)])
    return F,J,p


def match_boxes(Xq,Wq,vertices,G,p,weights):
    """Match exact algebraic interval orbit boxes bijectively to stored decimals."""
    boxes = list(vertices)
    for g in G:
        boxes.append([idot([c.interval() for c in row],p) for row in g])
    X = np.array(Xq,dtype=float)
    centers = np.array([[midpoint(c) for c in b] for b in boxes])
    dist,idx = cKDTree(X).query(centers)
    if len(set(map(int,idx)))!=72 or float(dist.max())>1e-6:
        return None
    worst = 0.
    for i,j in enumerate(idx):
        b = boxes[i]
        # Rigorous coordinate and weight errors, not the floating matching distance.
        err = max(max(abs(Fraction(float(lo))-v),abs(Fraction(float(hi))-v)) for (lo,hi),v in zip(b,Xq[j]))
        w = weights[0 if i<12 else 1]
        ew = max(abs(Fraction(float(w[0]))-Wq[j]),abs(Fraction(float(w[1]))-Wq[j]))
        worst = max(worst,vr.frac_hi(3*err),vr.frac_hi(ew))
    # The disjoint stored-node neighborhoods make the exact orbit images
    # distinct. Compare exact rational L-infinity distances to the certified
    # upper bound (which also bounds the L-infinity position error).
    separation = min(max(abs(a-b) for a,b in zip(Xq[i],Xq[j]))
                     for i in range(len(Xq)) for j in range(i))
    if separation <= 2*Fraction(float(worst)):
        return None
    return worst


def prove(n,Xq,Wq):
    """Support the canonical oriented icosahedral orbit, no assumption of literature identity."""
    if n>14 or len(Wq)!=72 or min(Wq)<=0:
        return None
    V,G,values = group()
    vertices = normalized_vertices(V)
    X = np.array(Xq,dtype=float)
    centers = np.array([[midpoint(a) for a in v] for v in vertices])
    ds,idx = cKDTree(X).query(centers)
    if max(ds)>1e-7 or len(set(idx))!=12:
        return None
    other = next(j for j in range(72) if j not in set(idx))
    base = [const(v) for v in Xq[other]]
    axes = tuple(j for j in range(3) if j!=int(np.argmax(np.abs(X[other]))))
    u0 = [const(Wq[int(idx[0])]),const(Wq[other]),const(0),const(0)]
    F,J,_ = system(u0,base,axes,vertices,values)
    flo,fhi = np.array(F).T
    jlo,jhi = np.moveaxis(np.array(J),2,0)
    fm,fr = vr.to_midrad(flo,fhi)
    jm,jr = vr.to_midrad(jlo,jhi)
    try:
        C = np.linalg.inv(jm)
    except np.linalg.LinAlgError:
        return None
    cf,cr = vr.mm_iv(fm[None,:],fr[None,:],C.T)
    RF = vr.up(np.abs(cf[0])+cr[0])
    rho = float(vr.up(max(4*RF.max(),1e-14)))
    for _ in range(5):
        box = [(vr.dn(a-rho),vr.up(b+rho)) for a,b in u0]
        if min(box[0][0],box[1][0])<=0:
            return None
        _,Jb,p = system(box,base,axes,vertices,values)
        lo,hi = np.moveaxis(np.array(Jb),2,0)
        jm,jr = vr.to_midrad(lo,hi)
        qm,qr = vr.mm_iv(jm.T,jr.T,C.T)
        Qabs = vr.up(vr.up(np.abs(np.eye(4)-qm.T))+qr.T)
        rowsum = vr.up(Qabs.sum(axis=1)*(1+vr.gamma(6))+4*vr.TINY)
        need = vr.up(RF+vr.up(rho*rowsum))
        if np.all(need<rho):
            dist = match_boxes(Xq,Wq,vertices,G,p,box[:2])
            if dist is None or dist>1e-6:
                return None
            return dict(proved=True,mode=MODE,r=rho,equations=4,unknowns=4,dist=dist,
                        pos=True,neg=False,inside=True,outside=False,weights_proved="P",
                        quality_proved="PI",contraction=float(rowsum.max()),
                        ratio=float(vr.up((need/rho).max())))
        if rowsum.max()>=1:
            break
        rho = float(vr.up(rho*2))
    return None
