"""Exact fixed-orbit proof for positive signed-permutation rules on S^3.

A rule invariant under the 384 signed permutations integrates odd monomials
to zero. Every remaining monomial is a polynomial in the four squares y_i.
On the sphere sum(y_i) = 1, so homogeneous even monomials of half-degree
floor(n/2), averaged over permutations, span all required invariant moments.

Keep the orbit shapes almost unchanged: round their squares to nearby
rationals with one common denominator while enforcing their sum exactly.
The exact coordinates are signed square roots of these rationals. A square
linear system in the per-node orbit weights then has rational coefficients
and a rational right-hand side. Solve it in FLINT, and bound every
coordinate and weight displacement from the exact stored decimals.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations, product
import math

DEN = 12 * 2**56  # divisible by every possible coordinate multiplicity
DISTANCE_LIMIT = Fraction(1, 10**11)


def signed_patterns(values):
    return {tuple(s * v for s, v in zip(signs, p))
            for p in set(permutations(values))
            for signs in product((-1, 1), repeat=4)}


def rounded_squares(key):
    counts = Counter(key)
    vals = [v for v in counts if v]
    if not vals:
        return None
    norm = sum(v * v * counts[v] for v in vals)
    ys = [round(DEN * v * v / norm) for v in vals]
    ms = [counts[v] for v in vals]
    delta = DEN - sum(m * y for m, y in zip(ms, ys))
    # With at most four coordinates and a common denominator divisible by
    # their multiplicities, rounding can be balanced by tiny integer shifts.
    shifts = min((z for z in product(range(-4, 5), repeat=len(ms))
                  if sum(m * u for m, u in zip(ms, z)) == delta),
                 key=lambda z: sum(abs(u) for u in z), default=None)
    if shifts is None:
        return None
    by = {Fraction(0): 0}
    by.update({v: y + u for v, y, u in zip(vals, ys, shifts)})
    result = tuple(by[v] for v in key)
    if (sum(result) != DEN or any(y <= 0 for v, y in zip(key, result) if v)
            or len(set(result)) != len(set(key))
            or result != tuple(sorted(result))):
        return None
    return result


def homogeneous_exponents(k):
    for a in range(k // 4 + 1):
        for b in range(a, (k - a) // 3 + 1):
            for c in range(b, (k - a - b) // 2 + 1):
                yield (a, b, c, k - a - b - c)


def normalized_moment(e):
    return Fraction(math.prod(math.prod(range(1, 2 * a, 2)) for a in e),
                    math.prod(range(4, 4 + 2 * sum(e), 2)))


def prove_signed_permutations(n, Xq, Wq):
    # This optional fast path is deliberately only for complete positive
    # orbits with a square fixed-node system. Other rules use existing proofs.
    if len(Xq) != len(Wq) or not Xq or min(Wq) <= 0:
        return None
    groups = defaultdict(list)
    for x, w in zip(Xq, Wq):
        if len(x) != 4:
            return None
        groups[tuple(sorted(map(abs, x)))].append((tuple(x), w))
    k = n // 2
    exps = list(homogeneous_exponents(k))
    m = len(exps)
    if len(groups) != m:
        return None
    columns = [[] for _ in exps]
    orbits = []
    used_squares = set()
    dist = Fraction(0)
    for key, rows in groups.items():
        expected = signed_patterns(key)
        if len(rows) != len(expected) or {x for x, _ in rows} != expected:
            return None
        ys = rounded_squares(key)
        if ys is None or ys in used_squares:
            return None
        used_squares.add(ys)
        # Exact square roots keep signs and permutations. Since
        # |sqrt(y)-x| = |y-x^2|/(sqrt(y)+x), bound the distance without
        # approximating sqrt(y). Zeros are unchanged.
        for x, y in zip(key, ys):
            if x:
                dist = max(dist, abs(x * x - Fraction(y, DEN)) / x)
        if dist > DISTANCE_LIMIT:
            return None
        perm = set(permutations(ys))
        sign = 2 ** sum(y > 0 for y in ys)
        for out, e in zip(columns, exps):
            out.append(sign * sum(math.prod(v**a for v, a in zip(p, e)) for p in perm))
        orbits.append(rows)
    # Integer matrix: each homogeneous moment has denominator DEN**k.
    # Clear the rational moment denominators on the right, solve exactly,
    # then divide the per-node weights by the same common multiplier.
    moments = [normalized_moment(e) for e in exps]
    common = math.lcm(*(v.denominator for v in moments))
    rhs = [int(v * DEN**k * common) for v in moments]
    try:
        from flint import fmpz_mat
        A = fmpz_mat(columns)
        b = fmpz_mat(m, 1, rhs)
        solution = A.solve(b)
        if A * solution != b:
            return None
    except (ArithmeticError, ValueError, ImportError):
        return None
    for i, rows in enumerate(orbits):
        q = solution[i, 0] / common
        w = Fraction(int(q.numerator), int(q.denominator))
        if w <= 0:
            return None
        dist = max(dist, max(abs(v-w) for _, v in rows))
    if dist > DISTANCE_LIMIT:
        return None
    return dict(proved=True, mode="sphere3-signed-permutation-fixed-orbits",
                dist_exact=dist, pos=True, neg=False,
                equations=m, unknowns=m, orbits=m)
