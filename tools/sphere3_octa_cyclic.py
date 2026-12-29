"""Exact certificate for the 336-node binary-octahedral × C14 S³ rule.

The right binary octahedral group is the complete lift of the 24 proper
signed coordinate permutations. Left multiplication by the circle generated
by the first quaternion unit gives the Hopf fibration q -> q^-1 i q. The
discrete C14 average agrees with the full circle on degree <= 15 polynomials,
except the holomorphic/antiholomorphic degree-14 terms (odd total degree
cancels by inversion). Their octahedral projection vanishes: the dimension
of binary-octahedral invariants in Sym^14(C²) is exactly zero, checked by the
character average below.

The full circle average of a polynomial of degree 2m is a polynomial of
degree <= m in the Hopf vector: invariant monomials are products of m complex
bilinears, which on S³ are affine-linear in the Hopf coordinates. Haar
measure pushes forward to uniform S². The proper octahedral orbit of the
Hopf vector below integrates degree 7 on S². Thus the S³ product is exact
through degree 15 independently of the unobservable circle phase.
"""
from fractions import Fraction as F
import itertools, math
import numpy as np
from scipy.spatial import cKDTree
from verify_4d import CLASS_TOL, _aq, up


def cheb_u_even(k,t):
    """U_k(a) for even k, with t=a² and exact rational arithmetic."""
    prev,cur=F(1),4*t-1
    if k==0:return prev
    for _ in range(k//2-1):
        prev,cur=cur,(4*t-2)*cur-prev
    return cur


def invariant_dimension(k):
    # Scalar part squared and multiplicity for binary octahedral elements.
    return sum(c*cheb_u_even(k,t) for c,t in
               [(2,F(1)),(18,F(0)),(16,F(1,4)),(12,F(1,2))])/48


def multiply(q,r):
    x,y,z,w=q; a,b,c,d=r
    return [w*a+x*d+y*c-z*b,w*b-x*c+y*d+z*a,
            w*c+x*b-y*a+z*d,w*d-x*a-y*b-z*c]


def conj(q):return [-q[0],-q[1],-q[2],q[3]]

def normalize(q):
    n=sum(v*v for v in q).sqrt()
    return [v/n for v in q]


def binary_octahedral(A):
    z=A(0);one=A(1);h=(one/2).sqrt()
    for i in range(4):
        for s in (-1,1):
            yield [s*one if j==i else z for j in range(4)]
    for s in itertools.product((-1,1),repeat=4):
        yield [A(v)/2 for v in s]
    for i,j in itertools.combinations(range(4),2):
        for s,t in itertools.product((-1,1),repeat=2):
            yield [s*h if k==i else t*h if k==j else z for k in range(4)]


def square_root_intervals(A):
    # The squared coordinates are the 3 roots of
    # t³ - t² + t/5 - 1/105. Disjoint exact rational sign-changing
    # intervals prove all three roots exist, and Vieta gives the moments.
    def p(t):return t**3-t*t+t/5-F(1,105)
    out=[]
    for lo,hi in [(F(7,100),F(8,100)),(F(17,100),F(19,100)),(F(75,100),F(76,100))]:
        assert p(lo)*p(hi)<0
        for _ in range(160):
            mid=(lo+hi)/2
            if p(mid)*p(lo)>0:lo=mid
            else:hi=mid
        out.append((_aq((lo+hi)/2)+A(0,_aq((hi-lo)/2))).sqrt())
    return out


def prove_octa_cyclic(n,Xq,Wq):
    if not 1<=n<=15 or len(Xq)!=336:return None
    if invariant_dimension(14)!=0:return None
    # Check all nontrivial S² even symmetric moments through degree 6:
    e1,e2,e3=F(1),F(1,5),F(1,105)
    expected={(1,):e1/3,(2,):(e1*e1-2*e2)/3,
              (1,1):e2/3,(3,):(e1**3-3*e1*e2+3*e3)/3,
              (2,1):(e1*e2-3*e3)/6,(1,1,1):e3}
    if expected!={(1,):F(1,3),(2,):F(1,5),(1,1):F(1,15),(3,):F(1,7),
                  (2,1):F(1,35),(1,1,1):F(1,105)}:return None
    # Odd moments: sign changes of two coordinates kill mixed parity.
    # All odd exponent triples of total degree <=7 have repeated
    # exponents; an odd permutation with one sign reversal cancels each.
    import flint
    with flint.ctx.workprec(180):
        A=flint.arb;z=A(0);one=A(1)
        original=normalize([_aq(x) for x in Xq[0]])
        v0=multiply(multiply(conj(original),[one,z,z,z]),original)[:3]
        # Match root order and signs to the supplied representative (only
        # a proposal). Rigorous distance validation below checks everything.
        roots=square_root_intervals(A)
        order=sorted(range(3),key=lambda j:abs(float(v0[j])))
        v=[None]*3
        for j,r in zip(order,roots):v[j]=r if float(v0[j])>0 else -r
        # Exact quaternion sending v to v0, preserving chosen phase.
        cross=[v[1]*v0[2]-v[2]*v0[1],v[2]*v0[0]-v[0]*v0[2],v[0]*v0[1]-v[1]*v0[0]]
        dot=sum(a*b for a,b in zip(v,v0))
        q=multiply(original,normalize(cross+[one+dot]))
        points=[]
        for j in range(14):
            sn,cs=(A(j)/7).sin_cos_pi()
            l=[sn,z,z,cs]
            for r in binary_octahedral(A):
                points.append(multiply(multiply(l,q),r))
        # The common central inversion occurs twice, so keep one of the
        # pairs j and j+7, retaining 7*48=336 distinct points.
        points=points[:336]
        mids=np.array([[float(v.mid()) for v in p] for p in points])
        _,ix=cKDTree(mids).query(np.array(Xq,dtype=float),p=np.inf)
        if len(set(ix))!=336:return None
        def exact_upper(v):
            m,e=v.abs_upper().man_exp()
            return F(int(m))*F(2)**int(e)
        bound=max(exact_upper(_aq(x)-y)
                  for p,j in zip(Xq,ix) for x,y in zip(p,points[j]))
        bound=max(bound,max(abs(w-F(1,336)) for w in Wq))
        if bound>F(CLASS_TOL):return None
        if any(max(abs(x-y) for x,y in zip(Xq[i],Xq[j]))<=2*bound for i in range(336) for j in range(i)):
            return None
        return dict(proved=True,mode='exact-sphere3-octahedral-cyclic',dist_exact=bound,dist=up(bound),pos=True,neg=False)
