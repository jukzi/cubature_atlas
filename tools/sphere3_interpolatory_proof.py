"""Exact witness for unisolvent cubature systems on the 3-sphere.

Stereographic projection from a nearby rational chart yields exact rational
unit-norm points. Solve the complete restricted polynomial moment system
with rigorous Arb intervals; the exact solution must be close to every stored value.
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
    # Arb's certified linear solve encloses the unique solution of the
    # exact rational point matrix. Unlike exact rational elimination, its
    # memory scales with working precision rather than determinant bit size.
    import flint
    budget = memory_budget()

    def ball(x):
        return flint.arb(flint.fmpq(x.numerator, x.denominator))

    for precision in (128, 256, 512):
        # Account for the matrix, its factorisation/preconditioner and
        # temporary interval matrices; respect half available RAM.
        required = 8 * M*M * (128 + 4*((precision+7)//8))
        if budget is not None and required > budget:
            return None
        with flint.ctx.workprec(precision):
            powers = [[[(ball(x)**k) for k in range(n+1)] for x in p] for p in pts]
            A = flint.arb_mat([[v[0][a]*v[1][b]*v[2][c]*v[3][d] for v in powers]
                              for a,b,c,d in exps])
            rhs = flint.arb_mat([[ball(radial_moment(e, True))] for e in exps])
            try:
                w = A.solve(rhs)
            except (ValueError, ZeroDivisionError):
                continue
            if not all(w[i,0].is_finite() for i in range(M)):
                continue
            # The exact rational solution lies in these balls. The upper
            # endpoint of the absolute error is a finite exact dyadic.
            upper = max(abs(w[i,0] - ball(Wq[i])).upper().fmpq() for i in range(M))
            dist = max(delta, F(int(upper.p), int(upper.q)))
            if dist > F(1,10**12):
                continue
            pos = all(w[i,0] > 0 for i in range(M))
            neg = any(w[i,0] < 0 for i in range(M))
            if not pos and not neg:
                continue
            return dict(proved=True, mode="arb-sphere3-interpolatory",
                        dist_exact=dist, dist=up(dist), pos=pos, neg=neg,
                        equations=M, unknowns=M)
    return None
