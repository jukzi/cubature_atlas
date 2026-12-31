"""Certified fixed-node moment solve for positive pentatope interpolation rules.

Use the same homogeneous Jacobi polynomials as the interpolation metric,
but evaluate them with rigorous Arb enclosures and no square-root scaling.
The nested Jacobi polynomials form an orthogonal basis by successive Duffy
integration. All nonconstant basis functions integrate to zero, while the
constant one integrates to 1/24. Thus an interval-certified square solve
proves every moment through degree n, not just numerical unisolvence.
"""
import math
from fractions import Fraction as F


def _indices(total, dim):
    if dim == 1:
        yield (total,)
    else:
        for i in range(total + 1):
            for tail in _indices(total - i, dim - 1):
                yield (i,) + tail


def _jacobi(n, alpha, t, h):
    """Homogeneous h**j P_j^(alpha,0)(t/h), evaluated by recurrence."""
    import flint
    a = [flint.arb(1)]
    if n:
        a.append(((alpha+2)*t + alpha*h)/2)
    for j in range(1, n):
        b = 2*j + alpha
        a.append(((b+1)*((b+2)*b*t + alpha**2*h)*a[-1]
                   - 2*(j+alpha)*j*(b+2)*h*h*a[-2])
                 / (2*(j+1)*(j+alpha+1)*b))
    return a


def prove_interpolatory(n, Xq, Wq):
    """Return a rigorous nearby positive rule with the stored rational nodes."""
    import flint
    from add_interpolation import memory_budget
    from verify_4d import up

    M = math.comb(n+4, 4)
    if len(Xq) != M or len(Wq) != M or min(Wq) <= 0:
        return None
    if len(set(map(tuple, Xq))) != M:
        return None
    if any(len(p) != 4 or min(p) <= 0 or sum(p) >= 1 for p in Xq):
        return None

    def ball(q):
        return flint.arb(flint.fmpq(q.numerator, q.denominator))

    idxs = [e for k in range(n+1) for e in _indices(k, 4)]
    for precision in (128, 256, 512):
        # Matrix, factorisation and preconditioning temporaries. Avoid a
        # Python list of M^2 Arb objects. Budget half of currently free RAM.
        budget = memory_budget()
        required = 6*M*M*(64+2*((precision+7)//8))
        if budget is not None and required > budget:
            return None
        with flint.ctx.workprec(precision):
            A = flint.arb_mat(M, M)
            for i, p in enumerate(Xq):
                x = [ball(q) for q in p]
                cache = {}
                for axis in range(4):
                    h = 1 - sum(x[axis+1:])
                    t = 2*x[axis] - h
                    for prev in range(n+1 if axis else 1):
                        cache[axis, prev] = _jacobi(n-prev, 2*prev+axis, t, h)
                for j, (a,b,c,d) in enumerate(idxs):
                    A[j,i] = (cache[0,0][a] * cache[1,a][b]
                              * cache[2,a+b][c] * cache[3,a+b+c][d])
            rhs = flint.arb_mat(M, 1)
            rhs[0,0] = ball(F(1,24))
            try:
                w = A.solve(rhs)
            except (ValueError, ZeroDivisionError):
                del A
                continue
            del A
            if not all(w[i,0].is_finite() and w[i,0] > 0 for i in range(M)):
                continue
            upper = max(abs(w[i,0]-ball(Wq[i])).upper().fmpq() for i in range(M))
            distance = F(int(upper.p), int(upper.q))
            if distance > F(1,10**12):
                continue
            return dict(proved=True, mode="arb-pentatope-interpolatory",
                        dist_exact=distance, dist=up(distance), pos=True, neg=False,
                        equations=M, unknowns=M, wsum=sum(Wq))
    return None
