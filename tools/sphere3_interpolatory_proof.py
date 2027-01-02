"""Exact witness for unisolvent cubature systems on the 3-sphere.

Stereographic projection from a nearby rational chart yields exact rational
unit-norm points. Solve the complete restricted polynomial moment system
with rigorous Arb intervals; the exact solution must be close to every stored value.
"""
from fractions import Fraction as F
import math

from verify_4d import up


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


def _gegenbauer(n, twice_lambda, x, h):
    """Homogenized Gegenbauer (Chebyshev T at lambda=0)."""
    import flint
    a = [flint.arb(1)]
    if n:
        a.append((twice_lambda or 1)*x)
    for j in range(2, n+1):
        if twice_lambda == 0:
            a.append(2*x*a[-1] - h*a[-2])
        else:
            a.append(((2*j+twice_lambda-2)*x*a[-1]
                      - (j+twice_lambda-2)*h*a[-2])/j)
    return a


def _basis(n, p, exps):
    # Successive spherical conditional coordinates on S^3. An x4 factor
    # changes the inner Chebyshev measure to the second-kind measure.
    # Each homogeneous factor removes its square-root denominator.
    # Orthogonality then follows by integrating x3, x2 and x1 in that
    # order, with respective Gegenbauer parameters e, c+e+1/2, b+c+e+1.
    x, y, z, w = p
    h2 = 1-x*x
    h3 = h2-y*y
    inner = [_gegenbauer(n-e, 2*e, z, h3) for e in range(min(n,1)+1)]
    middle = [_gegenbauer(n-k, 2*k+1, y, h2) for k in range(n+1)]
    outer = [_gegenbauer(n-k, 2*k+2, x, 1) for k in range(n+1)]
    return [outer[b+c+d][a]*middle[c+d][b]*inner[d][c]*(w if d else 1)
            for a,b,c,d in exps]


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

    def ball(x):
        return flint.arb(flint.fmpq(x.numerator, x.denominator))

    for precision in (128, 256, 512):
        # Allocate the native Arb matrix directly, instead of holding a
        # second M-by-M Python array of Arb objects. Budget for its
        # factorisation and preconditioning temporaries as for pentatope.
        budget = memory_budget()
        required = 7*M*M*(64+2*((precision+7)//8))
        if budget is not None and required > budget:
            return None
        with flint.ctx.workprec(precision):
            A = flint.arb_mat(M, M)
            for i, p in enumerate(pts):
                values = _basis(n, [ball(x) for x in p], exps)
                for j, v in enumerate(values):
                    A[j,i] = v
            # Constant 1 integrates to one under normalized area;
            # every other basis function integrates to zero.
            rhs = flint.arb_mat(M, 1)
            rhs[0,0] = 1
            try:
                w = A.solve(rhs)
            except (ValueError, ZeroDivisionError):
                del A
                continue
            del A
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
