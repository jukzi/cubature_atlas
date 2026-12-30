"""Recognize and certify the signed degree-15 384-node spherical rule.

The algebraic template comes from Stoyanova (1992), equation (9),
https://www.mathnet.ru/eng/zvmmf2787.  Root isolation and every normalized
moment identity are checked exactly; the certificate never uses a rule id,
family, or approximate equality as evidence of polynomial exactness.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, permutations, product
import math

import numpy as np
from scipy.spatial import cKDTree
from verify_4d import radial_moment, sqrt_bounds, up


def _evaluate(poly, x):
    value = F(1)
    for c in poly:
        value = value * x + c
    return value


def _isolate(poly, brackets):
    """Enclose all roots of a monic polynomial in disjoint rational intervals."""
    if len(poly) != len(brackets):
        return None
    roots = []
    for lo, hi in brackets:
        flo, fhi = _evaluate(poly, lo), _evaluate(poly, hi)
        if not (0 <= lo < hi <= 1 and flo * fhi < 0):
            return None
        for _ in range(140):
            mid = (lo + hi) / 2
            fmid = _evaluate(poly, mid)
            if not fmid:
                lo = hi = mid
                break
            if flo * fmid < 0:
                hi = mid
            else:
                lo, flo = mid, fmid
        roots.append((lo, hi))
    if roots[0][0] <= 0 or any(a[1] >= b[0] for a, b in zip(roots, roots[1:])):
        return None
    # The disjoint sign changes isolate as many real roots as the degree:
    # these are every root, all simple, and their sum is -poly[0].
    return tuple(roots)


@lru_cache(maxsize=None)
def _power_sum(poly, k):
    """Exact power sums of the roots of a monic polynomial (Newton identities)."""
    if k == 0:
        return F(len(poly))
    value = -sum(poly[j - 1] * _power_sum(poly, k - j)
                 for j in range(1, min(k - 1, len(poly)) + 1))
    return value - k * poly[k - 1] if k <= len(poly) else value


def _distinct_sum(exps, power):
    """Sum over distinct labelled coordinate positions by inclusion-exclusion."""
    if not exps:
        return F(1)
    first, *rest = exps
    result = power(first) * _distinct_sum(rest, power)
    for j in range(len(rest)):
        merged = rest.copy()
        merged[j] += first
        result -= _distinct_sum(merged, power)
    return result


def _signed_intervals(squares):
    """Enumerate the complete signed-permutation orbit of the enclosed roots."""
    zeros = (F(0), F(0))
    coordinates = tuple((sqrt_bounds(lo)[0], sqrt_bounds(hi)[1]) if hi else zeros
                        for lo, hi in squares)
    coordinates += (zeros,) * (4 - len(coordinates))
    points = set()
    for p in set(permutations(coordinates)):
        choices = [((a, b), (-b, -a)) if b else (zeros,) for a, b in p]
        points.update(product(*choices))
    return sorted(points)


def _template():
    # Normalized per-node weights and monic polynomials in the squared
    # abscissae, calculated exactly from the published invariant equations.
    pair = (F(-1), F(117, 560))
    triple = (F(-1), F(273, 1352), -F(3, 1352))
    q2 = _isolate(pair, ((F(0), F(1, 2)), (F(1, 2), F(1))))
    q3 = _isolate(triple, ((F(0), F(1, 10)), (F(1, 10), F(1, 2)), (F(1, 2), F(1))))
    if q2 is None or q3 is None or pair[0] != -1 or triple[0] != -1:
        return None
    # Each algebraic orbit lies on the sphere by Vieta; all fixed
    # squared-coordinate patterns are independently checked for unit sum.
    fixed = ((F(1),), None, (F(1, 2),) * 2, None, (F(1, 3),) * 3,
             (F(3, 16),) * 3 + (F(7, 16),), (F(1, 4),) * 4)
    algebraic = {1: (pair, q2), 3: (triple, q3)}
    weights = (F(19421, 4717440), -F(6125, 145314), F(1307, 77280),
               F(28561, 2479680), F(21141, 5143040), F(128, 19845), -F(3, 280))
    orbits = []
    for i, (values, weight) in enumerate(zip(fixed, weights)):
        if i in algebraic:
            poly, roots = algebraic[i]
            squares = roots
            power = lambda k, poly=poly: _power_sum(poly, k)
        else:
            if sum(values) != 1 or min(values) <= 0:
                return None
            squares = tuple((v, v) for v in values)
            power = lambda k, values=values: sum(v**k for v in values)
        points = _signed_intervals(squares)
        orbits.append((points, weight, power))
    if [len(points) for points, _, _ in orbits] != [8, 48, 24, 192, 32, 64, 16]:
        return None
    return orbits


def prove_stoyanova(n, Xq, Wq):
    """Prove by exact moments plus a bounded bijection, not by refitting."""
    if len(Xq) != 384 or len(Wq) != 384 or not 0 <= n <= 15 or min(Wq) >= 0:
        return None
    if any(len(p) != 4 for p in Xq):
        return None
    orbits = _template()
    if orbits is None:
        return None
    points = [p for pts, _, _ in orbits for p in pts]
    weights = [w for pts, w, _ in orbits for _ in pts]
    if len(set(points)) != 384:
        return None
    mids = np.array([[float((a + b) / 2) for a, b in p] for p in points])
    _, ix = cKDTree(mids).query(np.array(Xq, dtype=float), p=np.inf)
    if len(set(ix)) != len(points):
        return None
    # The tree only proposes a permutation. Confirm all distances using
    # the rational enclosures and exact supplied decimal coordinates/weights.
    dev = max(max(abs(x - a), abs(x - b)) for row, j in zip(Xq, ix)
              for x, (a, b) in zip(row, points[j]))
    dev = max(dev, max(abs(w - weights[j]) for w, j in zip(Wq, ix)))
    if dev > F(1, 10**12):
        return None
    # Every odd-coordinate monomial vanishes identically by sign symmetry.
    # Permutation invariance reduces the even monomials to sorted exponents.
    # Average each orbit over all ordered distinct positions of the
    # nonzero exponents, using Newton power sums for algebraic roots.
    for a in combinations_with_replacement(range(n // 2 + 1), 4):
        if sum(a) > n // 2:
            continue
        nonzero = [e for e in a if e]
        count = math.prod(range(5 - len(nonzero), 5))
        got = sum(len(pts) * w * _distinct_sum(nonzero, power) / count
                  for pts, w, power in orbits)
        if got != radial_moment(tuple(2 * e for e in a), True):
            return None
    return dict(proved=True, mode="exact-stoyanova-orbits", dist_exact=dev,
                dist=up(dev), pos=all(w > 0 for w in weights),
                neg=any(w < 0 for w in weights), orbits=len(orbits))
