"""Certified integer lower bound on cardinality of equal-weight Gaussian rules.

Rotate the outermost node to (sqrt(t),0,...). The radial Gamma(d/2,1)
moments force t > r0 via a rational localizing test, and exact integration
of squares gives N >= the diagonal Hermite Christoffel kernel K_m(t).
All inequalities are checked with Fraction; the floating-point generalized
eigensolve only proposes a rational polynomial and radius.
"""
import argparse
import itertools
import math
from fractions import Fraction
from functools import lru_cache
import numpy as np
from scipy.linalg import eigh


def moment(shape, k):
    return math.prod(shape + i for i in range(k))


def multiply(a, b):
    z = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            z[i + j] += x * y
    return z


def shift(a, t):
    z = [Fraction(0)] * len(a)
    for i, x in enumerate(a):
        for j in range(i + 1):
            z[j] += x * math.comb(i, j) * t ** (i - j)
    return z


def hermite(m):
    h = [[Fraction(1)], [Fraction(0), Fraction(2)]]
    for n in range(1, m):
        v = [Fraction(0)] + [2 * i for i in h[n]]
        for j, x in enumerate(h[n - 1]):
            v[j] -= 2 * n * x
        h.append(v)
    return h


@lru_cache(maxsize=None)
def certified_bound(d, q):
    m = q // 2
    if m < 1:
        return 1
    a = Fraction(d, 2)
    s = 1 - m % 2
    k = (m + m % 2) // 2
    # t^s (r0-t) p(t)^2 has physical degree <= q.
    A = np.array([[float(moment(a, i + j + s + 1)) for j in range(k)]
                  for i in range(k)])
    B = np.array([[float(moment(a, i + j + s)) for j in range(k)]
                  for i in range(k)])
    eig, v = eigh(A, B)
    radius = Fraction(math.floor((eig[-1] - 1e-8) * 10**7), 10**7)
    p = [Fraction(round(t * 10**10), 10**10)
         for t in (v[:, -1] / v[-1, -1])]
    pp = multiply(p, p)
    localizing = sum(c * (radius * moment(a, i + s) -
                          moment(a, i + s + 1))
                     for i, c in enumerate(pp))
    if localizing >= 0:
        raise ArithmeticError("failed rational localizing certificate")
    # K_m polynomial in t. Normalized physicists' Hermites square to
    # H_j(x)^2/(2^j j!) with the normalized Gaussian measure.
    h = hermite(m)
    K = [Fraction(0)] * (m + 1)
    for e in itertools.product(range(m + 1), repeat=d):
        if sum(e) > m:
            continue
        z = multiply(h[e[0]], h[e[0]])
        f = Fraction(1, 2**e[0] * math.factorial(e[0]))
        for j in e[1:]:
            f *= h[j][0] ** 2 / Fraction(2**j * math.factorial(j))
        for j, x in enumerate(z[::2]):
            K[j] += x * f
    # Nonnegative shifted coefficients prove monotonicity on [radius, inf).
    ks = shift(K, radius)
    if any(x < 0 for x in ks):
        raise ArithmeticError("failed monotonicity certificate")
    return math.ceil(ks[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, choices=(2, 3, 4))
    parser.add_argument("--degree", type=int)
    args = parser.parse_args()
    for d in [args.dimension] if args.dimension else [2, 3, 4]:
        for q in [args.degree] if args.degree else range(2, 21, 2):
            print(d, q, certified_bound(d, q))


if __name__ == "__main__":
    main()
