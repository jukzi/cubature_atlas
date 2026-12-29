
"""Exact rational-normal-curve witness for an eight-node cubic 4-simplex.

The compact nonsymmetric Slobodkins--Tausch degree-3 formula has a singular
full moment Jacobian. Its nodes are near a rational normal quartic that also
contains the six exact signed cubic simplex nodes (five coordinate
permutations of (3/7,1/7,...), and the center).

Construct such a curve exactly through the six signed nodes and one rational
anchor from the stored rule. Pull homogeneous barycentric monomials of degree
three back to polynomials of degree at most twelve on the curve. The signed
nodes define an exact linear functional there, including its value on the
leading coefficient (the point at infinity).

A monic degree-eight polynomial Q is adjusted using exact rational linear
algebra until L(t^j Q(t))=0 for j=0,...,4. Isolate eight distinct real roots
by rational sign changes. Lagrange weights for these roots are exact
algebraic numbers, enclosed by rational interval arithmetic. Division by Q
and interpolation of the remainder prove degree twelve, hence simplex degree
three. All five barycentric coordinates and all weights must be positive
throughout their certified boxes, and the witness must be within the same
1e-12 distance used by the atlas's other exact witness routes. The source
numbers never change: their full exact stored residual is checked separately.
"""
from fractions import Fraction as F
import itertools, math
import numpy as np
from scipy.linalg import qr


def mulpoly(p,q):
    r=[F(0)]*(len(p)+len(q)-1)
    for i,a in enumerate(p):
        for j,b in enumerate(q):r[i+j]+=a*b
    return r


def polynom(roots):
    p=[F(1)]
    for r in roots:p=mulpoly(p,[-r,F(1)])
    return p


def evalpoly(p,x):
    val=F(0)
    for c in reversed(p):val=val*x+c
    return val


def solve_exact(A,b):
    aug=[list(r)+[v] for r,v in zip(A,b)]
    n=len(aug)
    for j in range(n):
        k=next((k for k in range(j,n) if aug[k][j]),None)
        if k is None:raise ArithmeticError("singular exact coefficient matrix")
        aug[j],aug[k]=aug[k],aug[j]
        p=aug[j][j];aug[j]=[v/p for v in aug[j]]
        for k in range(n):
            if k!=j:
                p=aug[k][j];aug[k]=[x-p*y for x,y in zip(aug[k],aug[j])]
    return [r[-1] for r in aug]


def interval(x):
    return (x,x)


def iadd(a,b):
    return a[0]+b[0], a[1]+b[1]


def imul(a,b):
    v=[x*y for x in a for y in b];return min(v),max(v)


def idiv(a,b):
    if b[0]<=0<=b[1]:raise ArithmeticError("interval denominator includes zero")
    return imul(a,(1/b[1],1/b[0]))


def ieval(p,x):
    v=interval(F(0))
    for c in reversed(p):v=iadd(imul(v,x),interval(c))
    return v


def root_box(p,approx):
    # Search a small exact sign-changing bracket (one root), then bisect.
    x=F(round(approx*2**60),2**60)
    rad=F(1,2**60)
    for _ in range(48):
        l=x-rad;r=x+rad;fl=evalpoly(p,l);fr=evalpoly(p,r)
        if fl==0:return interval(l)
        if fr==0:return interval(r)
        if (fl<0)!=(fr<0):break
        rad*=2
    else:raise ArithmeticError("no root bracket")
    for _ in range(200):
        if r-l<F(1,2**180):break
        m=(l+r)/2;fm=evalpoly(p,m)
        if fm==0:return interval(m)
        if (fm<0)==(fl<0):l=m;fl=fm
        else:r=m
    return l,r


def curve_certificate(X,W,anchor):
    """Return rigorous exact distance, weight lower bound and barycentric margin."""
    # Six exact signed cubic nodes (five vertices moved to 3/7, center).
    # All weights here are physical simplex weights (volume 1/24).
    nodes=[tuple(F(3,7) if i==j else F(1,7) for j in range(5)) for i in range(5)]
    nodes.append((F(1,5),)*5)
    ww=[F(49,2880)]*5+[-F(25,576)]
    for a in itertools.product(range(4),repeat=5):
        if sum(a)!=3:continue
        if sum(w*math.prod(v**e for v,e in zip(p,a)) for p,w in zip(nodes,ww))!=F(math.prod(math.factorial(e) for e in a),math.factorial(7)):
            raise ArithmeticError("incorrect signed witness")
    # Given five exact signed nodes as basis, their center is the t=infinity
    # value of the rational curve. A seventh rational point fixes the root
    # parameters t_i of the five Lagrange-product basis polynomials.
    lam=[tuple(x)+(1-sum(x),) for x in X]
    alphas=[[(7*v-1)/2 for v in p] for p in lam]
    if 0 in alphas[anchor] or len(set(alphas[anchor]))!=5:return None
    roots=[1/(8*v) for v in alphas[anchor]]
    if len(set(roots))!=5:return None
    lp=[polynom([r for j,r in enumerate(roots) if j!=i]) for i in range(5)]
    s=[sum(p[j] for p in lp) for j in range(5)]
    coord=[[sum(nodes[i][j]*lp[i][k] for i in range(5)) for k in range(5)] for j in range(5)]
    mass=[ww[i]/evalpoly(lp[i],r)**3 for i,r in enumerate(roots)]
    moments=[sum(w*r**k for w,r in zip(mass,roots))+(ww[-1]/125 if k==12 else F(0)) for k in range(13)]
    # Obtain candidate t-values from any two largest-separated coefficients.
    ts=[]
    for a in alphas:
        i=max(range(5),key=lambda j:a[j]);j=min(range(5),key=lambda j:a[j])
        if i==j:return None
        ts.append((a[i]*roots[i]-a[j]*roots[j])/(a[i]-a[j]))
    q=polynom(ts)
    A=[[moments[i+j] for j in range(8)] for i in range(5)]
    # Select a well-conditioned 5-coefficient correction; all subsequent
    # orthogonality equalities and inversions are exact rationals.
    Af=np.array(A,dtype=float);sc=np.abs(Af).max(axis=1);sc[sc==0]=1
    _,_,piv=qr(Af/sc[:,None],pivoting=True)
    free=sorted(map(int,piv[:5]))
    delta=solve_exact([[row[j] for j in free] for row in A],[-sum(q[k]*moments[i+k] for k in range(9)) for i in range(5)])
    for i,d in zip(free,delta):q[i]+=d
    if any(sum(q[k]*moments[i+k] for k in range(9)) for i in range(5)):return None
    # The monic degree-eight polynomial now has 8 disjoint exact real root
    # brackets, hence all roots are simple and no root is missed.
    boxes=[root_box(q,t) for t in ts]
    ordered=sorted(boxes)
    if any(a[1]>=b[0] for a,b in zip(ordered,ordered[1:])):return None
    dist=F(0);wmin=F(1); margin=F(1)
    for t,x,w in zip(boxes,X,W):
        # Polynomial q/(t-r) synthetic quotient on each root interval.
        div=[interval(F(1))]
        for k in range(7,0,-1):div.insert(0,iadd(interval(q[k]),imul(t,div[0])))
        lq=interval(F(0))
        for c,m in zip(div,moments):lq=iadd(lq,imul(c,interval(m)))
        deriv=ieval([k*q[k] for k in range(1,9)],t)
        beta=idiv(lq,deriv)
        den=ieval(s,t)
        wt=imul(beta,imul(den,imul(den,den)))
        p=[idiv(ieval(c,t),den) for c in coord]
        if wt[0]<=0 or any(v[0]<=0 for v in p):return None
        wmin=min(wmin,wt[0]);margin=min(margin,*[v[0] for v in p])
        dist=max(dist,abs(wt[0]-w),abs(wt[1]-w),*(abs(z-v) for z,vv in zip(x,p[:4]) for v in vv))
    # Homogeneous barycentric monomials of degree three span all
    # polynomials through degree three on the simplex. Their pullback times
    # the denominator cubed is a polynomial of degree at most twelve.
    # The exact signed six-point moments, polynomial division by q, and
    # Lagrange interpolation of the remainder prove degree twelve on the
    # curve, hence degree three in simplex coordinates.
    return dist,wmin,margin

def prove_cubic8(Xq,Wq):
    """Find a certified nearby exact cubic rule; no approximate proof fallback."""
    if len(Xq)!=8 or len(Wq)!=8 or any(len(p)!=4 for p in Xq):
        return None
    X=[tuple(map(F,p)) for p in Xq]
    W=list(map(F,Wq))
    if len(set(X))!=8 or any(w<=0 for w in W) or any(min(*p,1-sum(p))<=0 for p in X):
        return None
    # Anchor selection is heuristic only: each successful witness is proved
    # independently using exact moments, rational roots brackets and intervals.
    for anchor in range(8):
        try:
            cert=curve_certificate(X,W,anchor)
        except (ArithmeticError,ValueError,OverflowError):
            continue
        if cert is None:
            continue
        dist,wmin,margin=cert
        if dist>F(1,10**12) or wmin<=0 or margin<=0:
            continue
        from verify_4d import up
        return dict(proved=True,mode="exact-cubic-simplex-curve",
                    dist_exact=dist,dist=up(dist),pos=True,neg=False,
                    wsum=sum(W))
    return None
