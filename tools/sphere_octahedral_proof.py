"""Exact-decimal, full signed-permutation S² interval Newton certificate.

Squared-coordinate invariant basis (3e2)^a (27e3)^b, 4a+6b<=p.
The symmetric polynomial theorem and e1=1 give the complete invariant
space; averaging any polynomial over Oh proves sufficiency. A graded,
exactly invertible dyadic basis transform is constructed from the
Dirichlet Gram matrix. All center computations and the interval matrix
solve use Arb; the stored rule is not refined or altered.

Related approach: J. Wuttke, s2q-explore v1.1.0,
doi:10.5281/zenodo.25519638 (invariant harmonics and interval Newton).
This implementation independently uses algebraic invariants, not the
source code or source-data certificates.
"""
from fractions import Fraction
from functools import lru_cache
import itertools
import math
from pathlib import Path
import sys

from flint import arb, arb_mat, fmpq, ctx


class Unavailable(Exception):
    """No certificate by this method; caller retains the old proof path."""


def require(condition, reason):
    if not condition:
        raise Unavailable(reason)


def ar(x):
    q = Fraction(x)
    return arb(fmpq(q.numerator, q.denominator))


def upper_float(x):
    return math.nextafter(float(x.upper()), math.inf)


def images(key):
    return {
        tuple(s*x for s, x in zip(sign, p))
        for p in set(itertools.permutations(key))
        for sign in itertools.product((-1, 1), repeat=3)
    }


@lru_cache(maxsize=2048)
def oddprod(k):
    return math.prod(range(1, 2*k, 2))


@lru_cache(maxsize=16384)
def moment(a, b):
    """Mean of the scaled invariant monomial, exactly rational."""
    numerator = 0
    for i in range(a+1):
        for j in range(a-i+1):
            k = a-i-j
            A, B, C = i+j+b, i+k+b, j+k+b
            numerator += (math.comb(a, i)*math.comb(a-i, j)
                          * oddprod(A)*oddprod(B)*oddprod(C))
    return Fraction(numerator * 3**a * 27**b, oddprod(2*a+3*b+1))


def degree(ab):
    return 4*ab[0]+6*ab[1]


def basis(p):
    rows = [(a, b) for a in range(p//4+1) for b in range((p-4*a)//6+1)]
    return sorted(rows, key=lambda ab: (degree(ab), ab))


def memory_fits(m, precision):
    """Conservative workspace estimate, proportional to actual system."""
    if m < 64:
        return True
    code_dir = str(Path(__file__).resolve().parents[1] / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    try:
        from search_memory import available_ram_bytes
        free = available_ram_bytes()
    except ImportError:
        return False
    # Arb interval matrix, Python triangular list, transformation products,
    # inverse, and solve temporaries. Include room for retained exact moments.
    need = 12*m*m*(precision//8+128) + 128*1024**2
    return free is not None and need <= free//2


def orbits(Xq, Wq):
    require(len(Xq) == len(Wq) and len(Wq) > 0, "empty or inconsistent nodes")
    groups = {}
    for x, w in zip(Xq, Wq):
        require(len(x) == 3 and w > 0, "positive 3D weights required")
        x = tuple(map(Fraction, x))
        w = Fraction(w)
        key = tuple(sorted(map(abs, x)))
        orbit = groups.setdefault(key, {})
        require(x not in orbit, "duplicate node")
        orbit[x] = w
    vals = []
    charts = []
    for key, orbit in sorted(groups.items()):
        require(set(orbit) == images(key) and len(set(orbit.values())) == 1,
                "not an exact full signed-permutation orbit")
        square = [x*x for x in key]
        norm = sum(square)
        require(norm > 0, "zero node")
        square = [x/norm for x in square]
        distinct = sorted(set(x for x in square if x))
        mul = [square.count(x) for x in distinct]
        start = len(vals)
        weight = next(iter(orbit.values()))
        vals.append(ar(weight).mid())
        vals.extend(ar(x).mid() for x in distinct[:-1])
        ids = [-1 if x == 0 else distinct.index(x) for x in square]
        charts.append((start, len(orbit), mul, ids, key, weight))
    return vals, charts


def stable_transform(rows):
    """Dyadic triangular T; Gram of T times basis bounds its L2 norms."""
    m = len(rows)
    G = arb_mat([[ar(moment(a+c, b+d)) for c, d in rows] for a, b in rows])
    L = [[arb(0) for _ in range(m)] for _ in range(m)]
    for i in range(m):
        for j in range(i+1):
            s = G[i, j] - sum(L[i][k]*L[j][k] for k in range(j))
            if i == j:
                require(s > 0, "Gram pivot not certified")
                L[i][j] = s.sqrt()
            else:
                L[i][j] = s/L[j][j]
    Linv = arb_mat(L).inv()
    T = arb_mat([[Linv[i,j].mid() if j <= i else arb(0)
                  for j in range(m)] for i in range(m)])
    require(all(not T[i,i].contains(0) for i in range(m)), "singular transform")
    gram = T*G*T.transpose()
    # The exact dyadic T is triangular, so no numerical rank criterion
    # is needed to establish span. The near-identity Gram check only
    # rejects ill-conditioned attempts. Its diagonal encloses exact norms.
    require(all(abs(gram[i,i]-1).upper() < ar("1e-6") for i in range(m)),
            "unstable transformed Gram diagonal")
    require(all(abs(gram[i,j]).upper() < ar("1e-6")
                for i in range(m) for j in range(i)),
            "unstable transformed Gram off diagonal")
    # Mean-normalized spherical polynomials up to degree q have
    # reproducing-kernel diagonal (q+1)^2, by the addition theorem.
    norms = [(degree(ab)+1)*gram[i,i].sqrt().upper()
             for i, ab in enumerate(rows)]
    return T, norms


def squared(X, start, mul):
    v = X[start+1:start+len(mul)]
    z = (arb(1)-sum(t*x for t, x in zip(mul[:-1], v)))/mul[-1]
    return v+[z]


def derivatives(mul, ids):
    return [
        [arb(0) if i < 0 else arb(1) if i == j
         else -arb(mul[j])/mul[-1] if i == len(mul)-1 else arb(0)
         for i in ids]
        for j in range(len(mul)-1)
    ]


def center_system(p, rows, charts, X):
    F = [arb(0) for _ in rows]
    J = [[arb(0) for _ in X] for _ in rows]
    for s, N, mul, ids, _, _ in charts:
        w = X[s]
        vs = squared(X, s, mul)
        u, v, t = [vs[i] if i >= 0 else arb(0) for i in ids]
        A, B = 3*(u*v+u*t+v*t), 27*u*v*t
        pa, pb = [arb(1)], [arb(1)]
        for _ in range(p//4):
            pa.append(pa[-1]*A)
        for _ in range(p//6):
            pb.append(pb[-1]*B)
        ders = []
        for du, dv, dt in derivatives(mul, ids):
            ders.append((3*(du*(v+t)+dv*(u+t)+dt*(u+v)),
                         27*(du*v*t+dv*u*t+dt*u*v)))
        for r, (a, b) in enumerate(rows):
            val = pa[a]*pb[b]
            F[r] += N*w*val
            J[r][s] = N*val
            for j, (da, db) in enumerate(ders):
                derivative = a*pa[a-1]*pb[b]*da if a else arb(0)
                if b:
                    derivative += b*pa[a]*pb[b-1]*db
                J[r][s+1+j] = N*w*derivative
    area = 4*arb.pi()
    for r, (a,b) in enumerate(rows):
        F[r] -= area*ar(moment(a,b))
    return arb_mat([[x] for x in F]), arb_mat(J)


def jacobian_box(rows, norms, charts, center_J, box, rho):
    J = arb_mat(center_J)
    for s, N, mul, ids, _, _ in charts:
        vs = squared(box, s, mul)
        require(all(x > 0 for x in vs), "chart crosses zero")
        A = derivatives(mul, ids)
        x = [vs[i].sqrt() if i >= 0 else arb(0) for i in ids]
        # L1 bounds on Euclidean first/second derivatives of sqrt chart.
        first = [sum(abs(a)/(2*t) for a,t,i in zip(Aj,x,ids) if i>=0)
                 for Aj in A]
        second = [[sum(abs(a*b)/(4*t**3) for a,b,t,i in zip(Aj,Ak,x,ids) if i>=0)
                   for Ak in A] for Aj in A]
        for r, ab in enumerate(rows):
            q = degree(ab)
            M = norms[r]
            # Along every unit great circle a degree q polynomial has
            # trig degree <=q. Bernstein gives |grad_S h|<=q M and
            # |Hess_S h(v,w)|<=q² M |v||w| (operator norm by polarization).
            # Tangential acceleration has norm <= ambient acceleration.
            d1 = [q*M*L for L in first]
            d2 = [[M*(q*q*first[j]*first[k]+q*second[j][k])
                   for k in range(len(A))] for j in range(len(A))]
            dW = N*rho*sum(d1)
            J[r,s] += arb(0,arb(dW).upper())
            for j in range(len(A)):
                dT = N*rho*(d1[j]+abs(box[s])*sum(d2[j]))
                J[r,s+1+j] += arb(0,dT.upper())
    return J


def root_distances(charts, box):
    coords = []
    maxdist = arb(0)
    maxweight = arb(0)
    for s, _, mul, ids, key, weight in charts:
        vs = squared(box, s, mul)
        require(all(x > 0 for x in vs) and
                all(vs[i] < vs[i+1] for i in range(len(vs)-1)), "orbit strata collide")
        require(box[s] > 0, "uncertain positive weight")
        maxweight = max(maxweight, abs(box[s]-ar(weight)).upper())
        xx = [vs[i].sqrt() if i >= 0 else arb(0) for i in ids]
        coords.append(xx)
        dist = sum(abs(x-ar(y)).upper()**2 for x,y in zip(xx,key)).sqrt().upper()
        maxdist = max(maxdist, dist)
    require(all(any(a.upper()<b.lower() or b.upper()<a.lower() for a,b in zip(u,v))
                for i,u in enumerate(coords) for v in coords[:i]), "distinct orbits not separated")
    return maxdist,maxweight


def stored_residual(p, Wq, B, W):
    """Rigorous relative residual for all stored monomials and harmonics.

    B bounds Euclidean displacement from a stored node to an exact unit
    witness, W the weight displacement. The actual stored coordinates
    (which need not have radius exactly 1) stay inside radius 1+B along
    the straight segment. A projected stored node has chord distance <=2B,
    hence geodesic distance <=pi B <4B, from the exact witness.
    """
    require(B < ar("0.01"), "stored node too far from witness")
    absweights = ar(sum(abs(Fraction(w)) for w in Wq))
    area = 4*arb.pi()
    mono = (absweights*p*B*(1+B)**max(0,p-1)+len(Wq)*W)/area
    # Harmonics use orthonormal mean normalization; conversion to current
    # stock surface-normalized residual divides by the area exactly.
    harmonic = arb(2*p+1).sqrt()*(absweights*4*p*B+len(Wq)*W)/area
    return max(mono.upper(), harmonic.upper())


def _prove(p, Xq, Wq, precision, radius):
    vals, charts = orbits(Xq, Wq)
    rows = basis(p)
    m = len(rows)
    require(m == len(vals), "not a square complete invariant system")
    require(memory_fits(m, precision), "workspace exceeds half available RAM")
    T, norms = stable_transform(rows)
    Fc, Jc = center_system(p, rows, charts, vals)
    F, J = T*Fc, T*Jc
    center = J.solve(F)
    step = max(abs(center[i,0]).upper() for i in range(m))
    # A single radius proposal based on rigorous center correction; the
    # interval test, not the proposal, decides. Floor avoids zero-width.
    rho = ar(radius).upper() if radius is not None else max(4*step, arb(2)**(-precision//2)).upper()
    require(rho < ar("1e-8"), "center correction exceeds witness limit")
    # Arb's stored ball radius may round outward; this is a superset
    # of the intended exact rho cube. Derivative suprema on the larger
    # Arb box bound the Jacobian on the intended cube.
    box = [x+arb(0,rho) for x in vals]
    Jbox = jacobian_box(rows, norms, charts, J, box, rho)
    # Rigorous solve certifies every matrix in the enclosure regular,
    # including the mean Jacobian M(y) along each center-to-y segment.
    # Strict inclusion makes y -> center - M(y)^(-1) F(center) a
    # continuous self-map of the intended cube. Brouwer gives a root;
    # all of its correction components belong to dx.
    dx = Jbox.solve(F)
    require(all(abs(dx[i,0]).upper() < rho for i in range(m)), "interval Newton inclusion failed")
    # The enclosed mean-Jacobian inverse correction gives a tighter
    # witness box than the existence box; root is center - dx.
    witness = [x-dx[i,0] for i,x in enumerate(vals)]
    B, W = root_distances(charts, witness)
    require(B < ar("1e-8") and W < ar("1e-8"), "witness too far from stored")
    residual = stored_residual(p, Wq, B, W)
    require(residual < ar("1e-11"), "stored residual bound exceeds tolerance")
    return dict(proved=True, mode="sym48-arb-invariant", equations=m, unknowns=m,
                r=upper_float(rho), dist=upper_float(max(B,W)), pos=True, neg=False,
                inside=True, outside=False, weights_proved="P", quality_proved="PI",
                res_bound=upper_float(residual), precision_bits=precision)


def prove(p, Xq, Wq, *, precision=None, radius=None):
    """Return a strict proof or None. No alteration to exact stored inputs."""
    if p < 0 or int(p) != p or not Wq:
        return None
    precision = precision or max(256,16*(p+3))
    old_precision, old_threads = ctx.prec, ctx.threads
    try:
        ctx.prec = precision
        ctx.threads = 1
        return _prove(p, Xq, Wq, precision, radius)
    except (Unavailable, ZeroDivisionError, ValueError, OverflowError):
        return None
    finally:
        ctx.prec = old_precision
        ctx.threads = old_threads
