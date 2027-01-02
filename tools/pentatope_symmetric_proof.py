"""Arb Krawczyk certificate in the complete S5-invariant Bernstein basis.

Homogeneous degree-p polynomials in the five barycentric variables restrict
bijectively to polynomials of degree <= p on sum(lambda)=1 (homogenization).
Their symmetric monomial orbit averages, one per partition of p into five
parts, therefore form a complete invariant basis. The normalized integral of
lambda**e is 4! prod(e!)/(p+4)!. Divide each orbit average by this rational
moment, and use normalized total orbit masses as the weight unknowns.

Arb encloses the Jacobian on the entire parameter box; a numerical pivoted
QR only chooses the free variables. The fixed exact dyadic midpoint of an
Arb inverse is a preconditioner, not an assumed inverse. The strict inclusion
certifies a nearby exact rule. All original nodes are bijectively matched and
all barycentric coordinates, weight signs and distinctness are certified.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import itertools
import math

import numpy as np
from scipy.linalg import qr

MODE = 'arb-pentatope-symmetric'


def partitions(n, k=5, minimum=0):
    if k == 1:
        if n >= minimum:
            yield (n,)
        return
    for a in range(minimum, n // k + 1):
        for b in partitions(n-a, k-1, a):
            yield (a,) + b


@lru_cache(maxsize=32)
def compressed(n, mult):
    # Group equal barycentric coordinates: collate permutations by the
    # exponent sum of each multiplicity class. This is purely integer algebra.
    starts = list(itertools.accumulate((0,) + mult))
    out = []
    for e in partitions(n):
        counts = Counter(tuple(sum(p[starts[i]:starts[i+1]]) for i in range(len(mult)))
                         for p in set(itertools.permutations(e)))
        scale = Fraction(math.factorial(n+4), 24*math.prod(math.factorial(i) for i in e)*sum(counts.values()))
        out.append((scale, tuple(counts.items())))
    return out


def _a(x):
    from flint import arb, fmpq
    return arb(fmpq(x.numerator, x.denominator)) if isinstance(x, Fraction) else arb(x)


def _system(n, orbits, centre, free=None, radius=None):
    from flint import arb, arb_mat
    m = sum(1 for _ in partitions(n))
    q = len(centre)
    f = [arb(-1) for _ in range(m)]
    fi = {v:k for k,v in enumerate(free)} if free is not None else {v:v for v in range(q)}
    jac = [[arb(0) for _ in range(len(fi))] for _ in range(m)]
    c = 0
    for orb, _, _, _ in orbits:
        mult = tuple(orb.mult)
        k = len(mult)
        w = centre[c]
        z = list(centre[c+1:c+k])
        if radius is not None:
            if c in fi:
                w = arb(w, radius)
            z = [arb(t, radius) if c+1+i in fi else t for i,t in enumerate(z)]
        z.append((1-sum(t*v for t,v in zip(mult[:-1], z)))/mult[-1])
        if any(not v > 0 for v in z) or not w > 0:
            raise ArithmeticError('positive simplex box not established')
        powers = []
        for v in z:
            p = [arb(1)]
            for _ in range(n):
                p.append(p[-1]*v)
            powers.append(p)
        inv = [1/v for v in z]
        for i, (scaleq, terms) in enumerate(compressed(n,mult)):
            scale = _a(scaleq)
            value = arb(0)
            grad = [arb(0) for _ in range(k)]
            for exps, count in terms:
                term = arb(count)
                for p,e in zip(powers,exps):
                    term *= p[e]
                value += term
                for j,e in enumerate(exps):
                    if e:
                        grad[j] += term*e
            value *= scale
            if radius is None:
                f[i] += w*value
            if c in fi:
                jac[i][fi[c]] = value
            last = grad[-1]*inv[-1]*scale
            for j in range(k-1):
                if c+j+1 in fi:
                    jac[i][fi[c+j+1]] = w*(grad[j]*inv[j]*scale-last*mult[j]/mult[-1])
        c += k
    return arb_mat(m,1,f), arb_mat(jac)


def _maxabs(matrix):
    return max(v.abs_upper() for v in matrix.entries())


def _norm(matrix):
    return max(sum(matrix[i,j].abs_upper() for j in range(matrix.ncols())).upper()
               for i in range(matrix.nrows()))


def _up(x):
    return float(np.nextafter(float(x.upper()), np.inf))


def _separated(Xq, distance):
    # Rational grid: if two stored nodes could become equal after movement
    # <= distance, their exact L-infinity distance is <= 2*distance. Only
    # adjacent cells of side 2*distance can contain such a pair.
    width = max(2*Fraction(distance), Fraction(1,2**60))
    grid = {}
    offsets = tuple(itertools.product((-1,0,1), repeat=4))
    for p in Xq:
        key = tuple(v//width for v in p)
        for offset in offsets:
            neighbour = tuple(a+b for a,b in zip(key,offset))
            for other in grid.get(neighbour, ()):
                if max(abs(x-y) for x,y in zip(p,other)) <= width:
                    return False
        grid.setdefault(key, []).append(p)
    return True


def _witness(n, orbits, centre, radius, Xq, Wq):
    """Certified exact witness distance and residual of every stored monomial.

    On [0,1]^4 a monomial of degree <= p has absolute value <= 1 and
    L-infinity Lipschitz constant <= p (sum of coordinate derivative bounds).
    For each matched exact witness node, write the difference of weighted
    monomials as (w_stored-w_exact)f(x_exact) +
    w_stored(f(x_stored)-f(x_exact)). The exact witness integrates all
    monomials. Thus the sum below divided by the volume bounds the actual
    stored residual, not merely the residual of the reconstructed orbit.
    """
    from flint import arb
    c = 0
    dev = arb(0)
    residual = arb(0)
    for o, _, _, group in orbits:
        k = len(o.mult)
        mass = centre[c]/(24*len(group))
        vals = centre[c+1:c+k]
        z = list(vals)+[(1-sum(m*v for m,v in zip(o.mult[:-1],vals)))/o.mult[-1]]
        # Even if every free coordinate moves by radius, the omitted
        # barycentric class moves by at most 4*radius. Mass is positive.
        if any(not v > 4*radius for v in z) or not mass > radius/(24*len(group)):
            return None
        points = [tuple(z[j] for j in p) for p in sorted(set(itertools.permutations(o.template)))]
        if len(points) != len(group):
            return None
        used = set()
        for i in group:
            # Nearest match is merely a proposal. Exact one-to-one assignment
            # and the outward displacement bound are checked independently.
            p = Xq[i]
            j = min(range(len(points)), key=lambda j:max(abs(float(v)-float(x)) for v,x in zip(points[j],p)))
            if j in used:
                return None
            used.add(j)
            dx = (max((_a(x)-v).abs_upper() for x,v in zip(p,points[j]))+4*radius).upper()
            dw = ((_a(Wq[i])-mass).abs_upper()+radius/(24*len(group))).upper()
            dev = max(dev,dx,dw)
            residual += dw + _a(Wq[i])*n*dx
        c += k
    d = _up(dev)
    if not math.isfinite(d) or not _separated(Xq,d):
        return None
    return d, _up(residual*24)


def prove(n, Xq, Wq, orbits):
    """Return (stored residual bound, existence certificate) or None."""
    try:
        return _prove(n, Xq, Wq, orbits)
    finally:
        compressed.cache_clear()


def _prove(n, Xq, Wq, orbits):
    from flint import arb, arb_mat, ctx
    from add_interpolation import memory_budget
    if not Wq or min(Wq) <= 0 or any(min(*p,1-sum(p)) <= 0 for p in Xq):
        return None
    if not orbits or sorted(i for _,_,_,group in orbits for i in group) != list(range(len(Xq))):
        return None
    m = sum(1 for _ in partitions(n))
    q = sum(1+o.nparam for o,*_ in orbits)
    budget = memory_budget()
    # Several dense Arb matrices and Python wrappers plus the cached terms.
    if q < m or (budget is not None and 1500*m*q+2000*m*120*16 > budget):
        return None
    with ctx.workprec(200):
        centre = []
        for o, values, _, group in orbits:
            centre.extend([_a(24*sum(Wq[i] for i in group)), *(_a(v) for v in values)])
        centre = [v.mid() for v in centre]
        f, J = _system(n,orbits,centre)
        jf = np.array([[float(J[i,j]) for j in range(q)] for i in range(m)])
        if not np.isfinite(jf).all():
            return None
        scale = np.max(abs(jf),axis=0)
        scale[scale==0] = 1
        _, piv = qr(jf/scale,mode='r',pivoting=True)
        free = sorted(map(int,piv[:m]))
        js = arb_mat([[J[i,j] for j in free] for i in range(m)])
        # The stored midpoint is an exact dyadic number. Certify the chosen
        # preconditioner anew on the complete parameter box below.
        y = arb_mat([[v.mid() for v in row] for row in js.inv().tolist()])
        del J,jf,js
        for _ in range(2):
            step = y*f
            for k,j in enumerate(free):
                centre[j] = (centre[j]-step[k,0].mid()).mid()
            f,_ = _system(n,orbits,centre,free)
        step = _maxabs(y*f)
        rho = (step*4+arb('1e-40')).upper()
        _, box = _system(n,orbits,centre,free,rho)
        identity = arb_mat(m,m)
        for i in range(m):
            identity[i,i] = 1
        contraction = _norm(identity-y*box)
        if not contraction < 1 or not step+contraction*rho < rho:
            return None
        # The map u -> u-Yf(u) maps the intended exact rho cube into itself.
        # Arb's outward radius may enlarge the evaluation box, which only
        # strengthens the inclusion test. ||I-YJ||<1 also proves Y invertible.
        result = _witness(n,orbits,centre,rho,Xq,Wq)
        if result is None:
            return None
        distance,residual = result
        if residual > 1e-11:
            return None
        return residual, dict(proved=True,mode=MODE,dist=distance,pos=True,neg=False,
                              equations=m,unknowns=q,orbits=len(orbits),box=_up(rho),
                              contraction_bound=_up(contraction),quality_proved='PI')
