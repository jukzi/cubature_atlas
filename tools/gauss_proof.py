"""Rigorous proof for the Gauss-Legendre / Gauss-Jacobi product rules of the family gauss_legendre.

The rules are products of three one-dimensional rules (Gauss-Jacobi with the weights (1 - t)^a, a = 0, 1, 2, on [-1, 1])
mapped to the domain (code/gauss_rules.py).  Their exactness for the total degree 2m - 1 is a theorem; what the proof
has to show is that the stored double precision numbers are the numbers of that exact rule up to a tiny distance.

For interval orders above 126, python-flint encloses the Legendre roots and
weights directly to retain precision in the derivative bound.
For the remaining tables a the m nodes are the zeros of the Jacobi polynomial P_m^(a,0).  The stored values give a bracket
[lo, hi] around each zero; the exact rational evaluation of the three-term recurrence shows a sign change of P_m^(a,0)
in every bracket, so, since P_m has exactly m zeros, each bracket contains exactly one zero.  The weights of the
Gauss-Jacobi rule are w = 2^(a+1) / ((1 - t^2) P'(t)^2) with P' = (m + a + 1) / 2 * P_{m-1}^(a+1,1); the derivative of
this polynomial is bounded on [-1, 1] by Szego's maximum C(n + q, n) (q = max(alpha, beta) >= 0), which gives a
rational enclosure of every weight from the value at the midpoint of its bracket.  Products and coordinate maps are
enclosed with outward rounded float intervals.

Result: an exact rule of the same structure (positive weights, all nodes strictly inside) within the distance dist of the
stored nodes and weights, and a bound of the residual of the stored numbers for all products of Legendre polynomials
(|P_k| <= 1, |P_k'| <= k (k + 1) / 2 on [-1, 1]).
"""
import math
from fractions import Fraction

import numpy as np

DIMS = {"interval": 1, "square": 2, "cube": 3, "triangle": 2, "tetra": 3, "pyramid": 3}
VOLUME = {"interval": 2, "square": 4, "cube": 8, "triangle": Fraction(1, 2), "tetra": Fraction(1, 6), "pyramid": Fraction(4, 3)}
RES_TOL = 1e-11
INF = float("inf")


def jacobi(n, a, b, x):
    """P_n^(a,b)(x) for rational x, exact."""
    if n == 0:
        return Fraction(1)
    p0 = Fraction(1)
    p1 = ((a + b + 2) * x + (a - b)) / 2
    for k in range(2, n + 1):
        s = 2 * k + a + b
        c = (s - 1) * (s * (s - 2) * x + a * a - b * b) * p1 - 2 * (k + a - 1) * (k + b - 1) * s * p0
        p0, p1 = p1, c / (2 * k * (k + a + b) * (s - 2))
    return p1


def sgn(v):
    return (v > 0) - (v < 0)


def bracket(m, a, guess):
    """Fractions lo < hi with a sign change of P_m^(a,0) in [lo, hi], near the float guess."""
    r = 2.0 ** -52
    g = Fraction(float(guess))
    for _ in range(40):
        lo, hi = g - Fraction(r), g + Fraction(r)
        slo, shi = sgn(jacobi(m, a, 0, lo)), sgn(jacobi(m, a, 0, hi))
        if slo != 0 and shi != 0 and slo != shi:
            break
        if slo == 0 or shi == 0:
            raise ArithmeticError("a bracket end is a zero of the Jacobi polynomial")
        r *= 2
    else:
        raise ArithmeticError("no sign change near the stored node")
    for _ in range(30):
        mid = (lo + hi) / 2
        sm = sgn(jacobi(m, a, 0, mid))
        if sm == 0:
            lo = hi = mid
            break
        if sm == slo:
            lo = mid
        else:
            hi = mid
    return lo, hi


def table(m, a, guesses):
    """Rigorous enclosures of the nodes t and the weights w of the m-point Gauss-Jacobi rule (1 - t)^a on [-1, 1]."""
    brackets = [bracket(m, a, g) for g in guesses]
    for i in range(m):
        lo, hi = brackets[i]
        if not (-1 < lo <= hi < 1) or (i and not brackets[i - 1][1] < lo):
            raise ArithmeticError("brackets are not ordered inside (-1, 1)")
    bound = Fraction(0)
    if m >= 2:
        bound = Fraction(m + a + 2, 2) * math.comb(m + a, m - 2)
    weights = []
    for lo, hi in brackets:
        mid = (lo + hi) / 2
        hw = (hi - lo) / 2
        q = jacobi(m - 1, a + 1, 1, mid) if m > 1 else Fraction(1)
        qlo, qhi = q - hw * bound, q + hw * bound
        if qlo <= 0 <= qhi:
            raise ArithmeticError("derivative enclosure contains zero")
        f = Fraction(m + a + 1, 2)
        dlo, dhi = f * min(abs(qlo), abs(qhi)), f * max(abs(qlo), abs(qhi))
        t2hi = max(lo * lo, hi * hi)
        t2lo = 0 if lo <= 0 <= hi else min(lo * lo, hi * hi)
        wlo = Fraction(2 ** (a + 1)) / ((1 - t2lo) * dhi * dhi)
        whi = Fraction(2 ** (a + 1)) / ((1 - t2hi) * dlo * dlo)
        weights.append((wlo, whi))
    return brackets, weights


def f_lo(q):
    f = float(q)
    return float(np.nextafter(f, -INF)) if Fraction(f) > q else f


def f_hi(q):
    f = float(q)
    return float(np.nextafter(f, INF)) if Fraction(f) < q else f


class Iv:
    """Float intervals (numpy arrays), every operation rounded outward."""

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, dtype=float)
        self.hi = np.asarray(hi, dtype=float)

    @staticmethod
    def out(lo, hi):
        return Iv(np.nextafter(lo, -INF), np.nextafter(hi, INF))

    def __add__(self, o):
        o = o if isinstance(o, Iv) else Iv(o, o)
        return Iv.out(self.lo + o.lo, self.hi + o.hi)

    def __rsub__(self, c):
        return Iv.out(c - self.hi, c - self.lo)

    def __mul__(self, o):
        o = o if isinstance(o, Iv) else Iv(o, o)
        c = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi]
        return Iv.out(np.minimum.reduce(c), np.maximum.reduce(c))

    def take(self, idx):
        return Iv(self.lo[idx], self.hi[idx])


def grid(m, d, order):
    """Index arrays of the nested loops (the first listed index is the outermost loop)."""
    ar = np.arange(m)
    mesh = np.meshgrid(*([ar] * d), indexing="ij")
    return [g.reshape(-1) for g in mesh]


def guesses(dom, m, X):
    """Float guesses of the nodes t in [-1, 1] of the tables a = 0, 1, 2 from the stored coordinates."""
    f = lambda i, c: float(X[i][c])
    g = {}
    if dom == "interval":
        g[0] = [f(i, 0) for i in range(m)]
    elif dom == "square":
        g[0] = [f(i * m, 0) for i in range(m)]
    elif dom == "cube":
        g[0] = [f(i * m * m, 0) for i in range(m)]
    elif dom == "triangle":
        v = [f(j, 1) for j in range(m)]
        g[1] = [2 * x - 1 for x in v]
        g[0] = [2 * f(i * m, 0) / (1 - v[0]) - 1 for i in range(m)]
    elif dom == "tetra":
        z = [f(k, 2) for k in range(m)]
        v = [f(j * m, 1) / (1 - z[0]) for j in range(m)]
        g[2] = [2 * x - 1 for x in z]
        g[1] = [2 * x - 1 for x in v]
        g[0] = [2 * f(i * m * m, 0) / ((1 - v[0]) * (1 - z[0])) - 1 for i in range(m)]
    elif dom == "pyramid":
        z = [f(k * m * m, 2) for k in range(m)]
        g[2] = [2 * x - 1 for x in z]
        g[0] = [f(i * m, 0) / (1 - z[0]) for i in range(m)]
    return g


def exact_rule(dom, m, T):
    """Float interval enclosures of the nodes (list of Iv per coordinate) and weights of the exact product rule."""
    t = {a: Iv([f_lo(b[0]) for b in T[a][0]], [f_hi(b[1]) for b in T[a][0]]) for a in T}
    w = {a: Iv([f_lo(b[0]) for b in T[a][1]], [f_hi(b[1]) for b in T[a][1]]) for a in T}
    one = Iv(1.0, 1.0)
    half = lambda x: Iv.out(x.lo * 0.5, x.hi * 0.5)
    unit = lambda x: half(x + 1.0)
    if dom == "interval":
        return [t[0]], w[0]
    if dom == "square":
        i, j = grid(m, 2, None)
        return [t[0].take(i), t[0].take(j)], w[0].take(i) * w[0].take(j)
    if dom == "cube":
        i, j, k = grid(m, 3, None)
        return [t[0].take(i), t[0].take(j), t[0].take(k)], w[0].take(i) * w[0].take(j) * w[0].take(k)
    if dom == "triangle":
        i, j = grid(m, 2, None)
        u = unit(t[0])
        v = unit(t[1])
        wu = half(w[0])
        w1 = Iv.out(w[1].lo * 0.25, w[1].hi * 0.25)
        x = u.take(i) * (1.0 - v.take(j))
        return [x, v.take(j)], wu.take(i) * w1.take(j)
    if dom == "tetra":
        i, j, k = grid(m, 3, None)
        u = unit(t[0])
        v = unit(t[1])
        z = unit(t[2])
        wu = half(w[0])
        w1 = Iv.out(w[1].lo * 0.25, w[1].hi * 0.25)
        w2 = Iv.out(w[2].lo * 0.125, w[2].hi * 0.125)
        hz = 1.0 - z.take(k)
        x = u.take(i) * (1.0 - v.take(j)) * hz
        y = v.take(j) * hz
        return [x, y, z.take(k)], wu.take(i) * w1.take(j) * w2.take(k)
    if dom == "pyramid":
        k, i, j = grid(m, 3, None)
        z = unit(t[2])
        w2 = Iv.out(w[2].lo * 0.125, w[2].hi * 0.125)
        h = 1.0 - z.take(k)
        return [h * t[0].take(i), h * t[0].take(j), z.take(k)], w[0].take(i) * w[0].take(j) * w2.take(k)
    raise ValueError(dom)


def _interval_sample_proof(n, Xq, Wq):
    """Compare exact stored decimals directly with enclosed Legendre roots and weights.

    Converting the root intervals to binary64 first would amplify rounding by
    n(n+1)/2 in the derivative bound. Keep these differences in ball arithmetic.
    """
    from flint import arb, ctx, fmpq

    def exact(q):
        return arb(fmpq(q.numerator, q.denominator))

    m = len(Wq)
    with ctx.workprec(192):
        total = arb(0)
        distance = 0.0
        previous = -1
        for i, ((x,), w) in enumerate(zip(Xq, Wq)):
            node, weight = arb.legendre_p_root(m, m - 1 - i, weight=True)
            if not (previous < node < 1 and weight > 0 and abs(x) <= 1):
                raise ValueError("Invalid interval node or Gauss-Legendre witness")
            previous = node
            dx = abs(exact(x) - node)
            dw = abs(exact(w) - weight)
            distance = max(distance, float(dx.upper()), float(dw.upper()))
            # |P_k| <= 1 and |P'_k| <= n(n+1)/2 for every k <= n.
            total += dw + abs(exact(w)) * dx * (n * (n + 1) // 2)
        bound = math.nextafter(float((total / 2).upper()), math.inf)
    minimum = min(Wq)
    stored = dict(res_bound=bound, res_ok=bound <= RES_TOL, margin_exact=float(min(1-abs(x) for x, in Xq)),
                  minw_exact=float(minimum), quality_exact="PI" if minimum > 0 else "NI")
    exist = dict(proved=True, mode="gauss-product", dist=math.nextafter(distance, math.inf),
                 pos=True, neg=False, inside=True, outside=False, quality_proved="PI")
    return stored, exist


def gauss_product_proof(dom, n, Xq, Wq):
    """(stored, exist) in the form of tools/verify_rigorous.py for a rule of the family gauss_legendre."""
    d = DIMS[dom]
    m = (n + 1) // 2
    if n != 2 * m - 1 or len(Wq) != m ** d:
        raise ValueError("not a Gauss product rule: degree %d with %d nodes" % (n, len(Wq)))
    if dom == "interval" and m > 126:
        if len(Xq) != m:
            raise ValueError("Inconsistent Gauss-Legendre node count")
        return _interval_sample_proof(n, Xq, Wq)
    X = [[float(v) for v in p] for p in Xq]
    G = guesses(dom, m, X)
    T = {a: table(m, a, G[a]) for a in G}
    nodes, weights = exact_rule(dom, m, T)
    # distance of the stored numbers to the exact rule, per node
    slack = 2.0 ** -53
    sx = np.array(X)
    sw = np.array([float(v) for v in Wq])
    dist_x = []
    dxs = []
    for c in range(d):
        diff = np.maximum(np.abs(sx[:, c] - nodes[c].lo), np.abs(sx[:, c] - nodes[c].hi))
        diff = diff * (1 + 2.0 ** -50) + slack * np.abs(sx[:, c]) + 1e-300
        dxs.append(diff)
        dist_x.append(float(diff.max()))
    dw = np.maximum(np.abs(sw - weights.lo), np.abs(sw - weights.hi))
    dw = dw * (1 + 2.0 ** -50) + slack * np.abs(sw) + 1e-300
    dist = max(max(dist_x), float(dw.max()))
    pos = bool(weights.lo.min() > 0)
    # margin and minimum weight of the stored decimals, exactly
    if dom == "pyramid":
        import pyramid
        marg = min(pyramid.margin(*p) for p in Xq)
    elif dom in ("interval", "square", "cube"):
        marg = min(1 - abs(v) for p in Xq for v in p)
    else:
        marg = min(min(min(p), 1 - sum(p)) for p in Xq)
    minw = min(Wq)
    quality = ("P" if minw > 0 else "N") + ("I" if marg >= 0 else "O")
    # residual of the stored numbers for all products of Legendre polynomials: weights and Markov-type node terms
    lip = Fraction(n * (n + 1), 2)
    scale = [1] * d
    if dom in ("triangle", "tetra"):
        scale = [2] * d
    elif dom == "pyramid":
        scale = [1, 1, 2]
    total = math.fsum(dw.tolist())
    # total degree k_1 + ... + k_d <= n: sum_c scale_c k_c (k_c + 1) / 2 dx_c <= n (n + 1) / 2 max_c (scale_c dx_c)
    worst_dx = np.max(np.stack([scale[c] * dxs[c] for c in range(d)]), axis=0)
    total += float(lip) * math.fsum((np.abs(sw) * worst_dx).tolist())
    vol = float(VOLUME[dom])
    bound = float(np.nextafter(total * (1 + 1e-9) / vol, INF))
    stored = dict(res_bound=bound, res_ok=bool(bound <= RES_TOL), margin_exact=float(marg), minw_exact=float(minw),
                  quality_exact=quality)
    exist = dict(proved=True, mode="gauss-product", dist=float(np.nextafter(dist, INF)), pos=pos, neg=False,
                 inside=True, outside=False, quality_proved="PI" if pos else "?I")
    return stored, exist


def prove_table(m, a, nodes, weights):
    """Largest distance of the stored m-point table (weight (1 - t)^a) to the exact Gauss-Jacobi rule, rigorous."""
    brackets, enclosed = table(m, a, nodes)
    worst = 0.0
    for t, w, (lo, hi), (wlo, whi) in zip(nodes, weights, brackets, enclosed):
        for stored, e0, e1 in ((Fraction(t), lo, hi), (Fraction(w), wlo, whi)):
            dist = max(abs(stored - e0), abs(stored - e1))
            # the stored decimal differs from its double by at most 2^-53 relative
            dist += abs(stored) * Fraction(1, 2 ** 52)
            worst = max(worst, f_hi(dist))
    return worst


def product_rule(domain, m, T):
    """Nodes (list of lists) and weights of the m-point product rule of the domain from the one-dimensional tables
    T[a] = (nodes, weights) of the Gauss-Jacobi rule with the weight (1 - t)^a, a = 0, 1, 2; only multiplications and maps."""
    L, J1, J2 = T[0], T[1], T[2]
    P = []
    W = []
    r = range(m)
    if domain == "interval":
        for i in r:
            P.append([L[0][i]])
            W.append(L[1][i])
    elif domain == "square":
        for i in r:
            for j in r:
                P.append([L[0][i], L[0][j]])
                W.append(L[1][i] * L[1][j])
    elif domain == "cube":
        for i in r:
            for j in r:
                for k in r:
                    P.append([L[0][i], L[0][j], L[0][k]])
                    W.append(L[1][i] * L[1][j] * L[1][k])
    elif domain == "triangle":
        u = [(v + 1) / 2 for v in L[0]]
        wu = [v / 2 for v in L[1]]
        v1 = [(v + 1) / 2 for v in J1[0]]
        w1 = [v / 4 for v in J1[1]]
        for i in r:
            for j in r:
                P.append([u[i] * (1 - v1[j]), v1[j]])
                W.append(wu[i] * w1[j])
    elif domain == "tetra":
        u = [(v + 1) / 2 for v in L[0]]
        wu = [v / 2 for v in L[1]]
        v1 = [(v + 1) / 2 for v in J1[0]]
        w1 = [v / 4 for v in J1[1]]
        z2 = [(v + 1) / 2 for v in J2[0]]
        w2 = [v / 8 for v in J2[1]]
        for i in r:
            for j in r:
                for k in r:
                    P.append([u[i] * (1 - v1[j]) * (1 - z2[k]), v1[j] * (1 - z2[k]), z2[k]])
                    W.append(wu[i] * w1[j] * w2[k])
    elif domain == "pyramid":
        for k in r:
            z = (1 + J2[0][k]) / 2
            h = 1 - z
            for i in r:
                for j in r:
                    P.append([h * L[0][i], h * L[0][j], z])
                    W.append(L[1][i] * L[1][j] * J2[1][k] / 8)
    else:
        raise ValueError(domain)
    return P, W
