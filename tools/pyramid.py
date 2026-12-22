"""Square pyramid with base [-1,1]^2 at z=0 and apex (0,0,1)."""

from fractions import Fraction
from functools import lru_cache
from math import comb, factorial

import numpy as np


# Gradients of the five affine face slacks, ordered base, +x, -x, +y, -y.
FACE_GRADIENTS = np.array([[0, 0, 1], [-1, 0, -1], [1, 0, -1],
                           [0, -1, -1], [0, 1, -1]], dtype=float)


def faces(points):
    return points @ FACE_GRADIENTS.T + [0, 1, 1, 1, 1]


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
