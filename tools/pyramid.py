"""Square pyramid with base [-1,1]^2 at z=0 and apex (0,0,1)."""

from fractions import Fraction
from functools import lru_cache
from math import comb, factorial


def margin(x, y, z):
    return min(z, 1 - z - max(abs(x), abs(y)))


@lru_cache(maxsize=16384)
def moment(a, b, c):
    """Integrate horizontal slices, then z^c (1-z)^(a+b+2) by the beta integral."""
    if a % 2 or b % 2:
        return Fraction(0)
    return Fraction(4 * factorial(c) * factorial(a + b + 2),
                    (a + 1) * (b + 1) * factorial(a + b + c + 3))


@lru_cache(maxsize=256)
def _terms(n):
    """Nonzero (power, coefficient) pairs of the ordinary Legendre polynomial."""
    return [(n - 2*k, Fraction((-1)**k * comb(n, k) * comb(2*n - 2*k, n), 2**n))
            for k in range(n//2 + 1)]


def legendre_integral(i, j, k):
    if i % 2 or j % 2:
        return Fraction(0)
    return sum(x*y*z*moment(a, b, c) for a, x in _terms(i)
               for b, y in _terms(j) for c, z in _terms(k))


@lru_cache(maxsize=16384)
def shifted_legendre_integral(i, j, k):
    """Integral of P_i(x) P_j(y) P_k(2z-1).

    Horizontal slices give (1-z)^(a+b+2). Rodrigues' formula and
    integration by parts give its integral against shifted P_k as
    (-1)^k (p!)^2 / ((p-k)! (p+k+1)!) for p >= k, zero otherwise.
    """
    if i % 2 or j % 2:
        return Fraction(0)
    out = Fraction(0)
    for a, ca in _terms(i):
        for b, cb in _terms(j):
            p = a + b + 2
            if p >= k:
                zint = Fraction((-1)**k * factorial(p)**2,
                                factorial(p-k) * factorial(p+k+1))
                out += 4 * ca * cb * zint / ((a+1) * (b+1))
    return out
