"""Small exact multiquadratic witness for Gaussian cubature pairs.

The search reconstructs candidate coordinates/normalized weights from the
exact input decimals. The proof does not assume those rational/radical
approximations are exact: every upper and lower moment is then verified by
rational arithmetic in the multiquadratic field. Arb bounds the distance from
the stored pair to the common exact witness and checks the sign and support.
"""
from fractions import Fraction as F
import math
from flint import arb


def add(a,b):
    out = a.copy()
    for k,v in b.items():
        out[k] = out.get(k,F(0))+v
    return {k:v for k,v in out.items() if v}


def mul(a,b):
    out = {}
    for i,x in a.items():
        for j,y in b.items():
            g = math.gcd(i,j)
            k = i*j//(g*g)
            out[k] = out.get(k,F(0))+x*y*g
    return {k:v for k,v in out.items() if v}


def root(q):
    """sqrt(q) as a rational multiple of one square-free radical."""
    if not q:
        return {}
    m = q.numerator*q.denominator
    w = 1
    k = 2
    while k*k <= m:
        square = k*k
        while m%square == 0:
            w *= k
            m //= square
        k += 1
    return {m:F(w,q.denominator)}


def reconstruct(x):
    y = float(x)
    if abs(y)<1e-14:
        return {}
    q = F(y*y).limit_denominator(10**5)
    if abs(abs(y)-math.sqrt(float(q)))<1e-13:
        return {k:v*(1 if y>0 else -1) for k,v in root(q).items()}
    # A finite second candidate family covers the rotated simplex layouts:
    # small rational linear combinations of sqrt(3), sqrt(15).
    a,b = math.sqrt(3),math.sqrt(15)
    for den in range(1,25):
        for j in range(-2*den,2*den+1):
            i = round((den*y-j*b)/a)
            if abs(y-(i*a+j*b)/den)<1e-13:
                return {k:v for k,v in ((3,F(i,den)),(15,F(j,den))) if v}
    return None


def rational_moment(e):
    if any(v%2 for v in e):
        return {}
    return {1:math.prod(F(math.prod(range(v-1,0,-2)),2**(v//2)) for v in e)}


def evaluate(tab,e):
    value = {1:F(1)}
    for t,k in zip(tab,e):
        value = mul(value,t[k])
    return value


def witness(family,dom,n,X,W,ix,w,q,qlow):
    from verify_embedding import ball,indices,weight_signs,upper_float,support_disjoint
    if (family!='vanzandt_gaussian_2019' or dom!='hyperspace_gauss'
            or (n,len(W),len(w)) not in ((4,16,6),(5,23,11))
            or len(X)!=len(W)):
        return None
    coords = [[reconstruct(v) for v in p] for p in X]
    if any(v is None for p in coords for v in p):
        return None
    def coord_key(p):
        return tuple(tuple(sorted(v.items())) for v in p)
    if len(set(map(coord_key,coords)))!=len(X):
        return None
    volume = arb.pi()**2
    def weights(values):
        return [F(float(v)/math.pi**2).limit_denominator(10**6) for v in values]
    H,L = weights(W),weights(w)
    if any(v==0 for v in H+L):
        return None
    def power(v):
        out=[{1:F(1)}]
        for _ in range(n):
            out.append(mul(out[-1],v))
        return out
    tabs=[[power(v) for v in p] for p in coords]
    def moment(e,ids,ww):
        out={}
        for i,v in zip(ids,ww):
            out=add(out,{k:v*c for k,c in evaluate(tabs[i],e).items()})
        return out
    for degree,ids,ww in ((n,range(len(W)),H),(n-2,ix,L)):
        if any(moment(e,ids,ww)!=rational_moment(e) for e in indices(dom,degree)):
            return None
    if not any(moment(e,ix,L)!=rational_moment(e) for e in indices(dom,n-1) if sum(e)==n-1):
        return None
    def embed(v):
        return sum(ball(c)*arb(k).sqrt() for k,c in v.items())
    xb=[[embed(c) for c in p] for p in coords]
    wh=[ball(v)*volume for v in H]
    wl=[ball(v)*volume for v in L]
    if not weight_signs(q,wh) or not weight_signs(qlow,wl):
        return None
    distances=[upper_float(abs(a-ball(b))) for p,r in zip(xb,X) for a,b in zip(p,r)]
    distances += [upper_float(abs(a-ball(b))) for a,b in zip(wh,W)]
    distances += [upper_float(abs(a-ball(b))) for a,b in zip(wl,w)]
    distance=max(distances)
    if distance>1e-12 or not support_disjoint(X,F(distance)):
        return None
    return dict(mode='joint-gaussian-algebraic-witness',dist=distance,
                equations=len(indices(dom,n))+len(indices(dom,n-2)))
