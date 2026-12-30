"""Exact witness for unisolvent cubature systems on the 3-sphere.

Stereographic projection from a nearby rational chart yields exact rational
unit-norm points. Solve the complete restricted polynomial moment system
over the rationals; the exact solution must be close to every stored value.
"""
from fractions import Fraction as F
import math

from verify_4d import radial_moment, up


def rational_sphere_point(x):
    """Choose the non-singular stereographic chart facing the largest coordinate."""
    pivot = max(range(4),key=lambda j:abs(x[j]))
    sign = 1 if x[pivot]>=0 else -1
    den = 1+sign*x[pivot]
    if den<=0:
        return None
    t = [x[j]/den for j in range(4) if j!=pivot]
    r = sum(v*v for v in t)
    p = [2*v/(1+r) for v in t]
    p.insert(pivot,sign*(1-r)/(1+r))
    return p


def prove_interpolatory(n,Xq,Wq):
    # The relation x_4^2 = 1 - x_1^2 - x_2^2 - x_3^2
    # reduces every polynomial through degree n to these monomials.
    M = math.comb(n+4,4)-(math.comb(n+2,4) if n>=2 else 0)
    if len(Xq)!=M or len(Wq)!=M:
        return None
    from add_interpolation import memory_budget
    # Rational elimination can grow denominators by a determinant's
    # bit length; account for this as well as the dense matrix entries.
    bit = max(max(abs(x.numerator).bit_length(),x.denominator.bit_length()) for p in Xq for x in p)
    required = M*M*max(128,8*bit*max(n,1)*M)//8
    budget = memory_budget()
    if budget is not None and required>budget:
        return None
    pts = [rational_sphere_point(p) for p in Xq]
    if any(p is None or sum(x*x for x in p)!=1 for p in pts):
        return None
    if len(set(map(tuple,pts)))!=M:
        return None
    delta = max(abs(a-b) for p,q in zip(Xq,pts) for a,b in zip(p,q))
    # Same small distance as the exact fixed spherical-design certificates.
    if delta>F(1,10**12):
        return None
    exps = [(a,b,c,d) for d in range(min(n,1)+1) for a in range(n-d+1)
            for b in range(n-d-a+1) for c in range(n-d-a-b+1)]
    if len(exps)!=M:
        return None
    import flint
    def fq(x):
        return flint.fmpq(x.numerator,x.denominator)
    A = flint.fmpq_mat([[fq(math.prod(x**k for x,k in zip(p,e))) for p in pts] for e in exps])
    rhs = flint.fmpq_mat([[fq(radial_moment(e,True))] for e in exps])
    try:
        w = A.solve(rhs)
    except (ValueError,ZeroDivisionError):
        return None
    if A*w!=rhs:
        return None
    W = [F(int(w[i,0].p),int(w[i,0].q)) for i in range(M)]
    dist = max([delta]+[abs(a-b) for a,b in zip(Wq,W)])
    if dist>F(1,10**12):
        return None
    pos = min(W)>0
    neg = min(W)<0
    if not pos and not neg:
        return None
    return dict(proved=True,mode="exact-sphere3-interpolatory",dist_exact=dist,dist=up(dist),
                pos=pos,neg=neg,equations=M,unknowns=M)
