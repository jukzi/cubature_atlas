"""Rigorous check of the cubature rules of the atlas with interval arithmetic.

Part 1, the stored numbers: every rule file is read with its decimal numbers taken exactly.
  - Node positions and weight signs are checked exactly in rational arithmetic.
  - The moment residual of the stored rule is enclosed rigorously for every basis polynomial up to the degree.
Closed Newton-Cotes uses a rational witness on the prescribed grid and exact interval bounds
for its decimal rounding errors (see newton_cotes_proof).
Part 2, existence of an exact rule: for other families a Krawczyk test proves that the moment equations have an exact solution
  in a small box around the stored rule, and that every rule in that box has the stored weight signs
  (all weights positive, or some negative). Where the nodes lie (inside, on the boundary or outside the domain)
  is NOT part of the proof: it is checked numerically on the stored nodes, in exact rational arithmetic with
  the tolerance INSIDE_TOL = 1e-12 (the same tolerance as tools/build_atlas.py). A node on the boundary or a
  few ulp outside therefore never makes a proof fail.
  - Box domains whose rule is symmetric under the full symmetry group (signs and permutations of the
    coordinates) use the symmetry-reduced equations; the proven rule is then symmetric as well.
  - All other rules use the full system in all node coordinates and weights.
  - If there are more unknowns than equations, the unknowns are restricted to an affine subspace through
    the stored rule (spanned by the rows of the Jacobian), which gives a square system.

Basis: on boxes products of Legendre polynomials P_k(x_c); on the simplex the orthogonal Dubiner (PKD) basis
for the existence proof (the Legendre products in t = 2x - 1 are far too ill-conditioned there) and the
Legendre products for the residual of the stored numbers. Pyramid existence proofs can retry with a
Jacobi basis orthogonal on the pyramid itself, without changing the stored-number check.
If that fails too, the test is repeated around a double-word centre with the residual summed exactly in integers
(exact_centre_residual_pyramid), which proves pyramid rules whose Newton step at the nearest floats is too large.
Exact integrals: 2^d resp. the volume for the constant and 0 otherwise; Legendre products on the simplex by exact
rational arithmetic.

Rounding model: IEEE 754 double precision, round to nearest.
  - Elementwise operations are widened by one unit in the last place (nextafter) in the safe direction.
  - A float matrix product of inner dimension k is enclosed by fl(A B) +- gamma(k) |A| |B| (plus an underflow
    term); this bound holds for every order of summation, with or without FMA, so also for blocked and
    multithreaded BLAS.
  - Basis factors at the box centres use exact arithmetic or certified rounding with integer error bounds.
    Both paths produce identical float enclosures.
  - Legendre products over a box of radius rho around t0: exact derivative bound max |P_k^(m)| on |t| <= R,
    which is P_k^(m)(R) for R >= 1.
  - PKD basis over a box: second-order Taylor form with exact derivatives at the centre; the remainder is
    bounded by interval enclosures of the third derivatives over the box.
  - Sums over the nodes use math.fsum (correctly rounded), widened by one unit in the last place.

Usage:
  python tools/verify_rigorous.py                     all rules
  python tools/verify_rigorous.py --changed origin/main   only rule files changed against a git revision
  python tools/verify_rigorous.py --save rules/.../<id>.json
Exit code 1 if a checked rule fails part 1, or (with --strict) if part 2 cannot prove it.
"""

import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from copy import copy, deepcopy
from collections import OrderedDict
from fractions import Fraction
from functools import lru_cache
from itertools import groupby
from itertools import permutations
from itertools import product

import numpy as np
import pyramid
from rule_io import unpack_rule, content_sha, smallest_first

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIM = {"interval": 1, "triangle": 2, "square": 2, "tetra": 3, "cube": 3, "pyramid": 3, "prism": 3, "tesseract": 4, "pentatope": 4, "hyperball": 4, "sphere3": 4, "line_gauss": 1, "plane_gauss": 2, "space_gauss": 3, "hyperspace_gauss": 4}
VOL = {"interval": Fraction(2), "triangle": Fraction(1, 2), "square": Fraction(4), "tetra": Fraction(1, 6), "cube": Fraction(8), "pyramid": Fraction(4, 3), "prism": Fraction(1)}
LEGENDRE = {"interval", "square", "cube", "pyramid", "prism", "tesseract"}
RES_TOL = 1e-11
INSIDE_TOL = 1e-12  # numerical tolerance for the node location of the stored rule (same as tools/build_atlas.py)
U = 2.0 ** -53
TINY = 2.0 ** -1000
# Points per block in the basis enclosure (memory: the temporaries grow with block size x number of basis functions).
POINT_BLOCK = int(os.environ.get("VR_POINT_BLOCK", "128"))
# Optional MiB of shared centre factors per large tetrahedron proof.
# Computing second derivatives up front costs extra if refinement moves the centre.
TETRA_CACHE_MIB = int(os.environ.get("VR_TETRA_CACHE_MIB", "0"))
# Limit the two dense product arrays used for stored-number residuals.
STORED_PAIR_LIMIT = int(os.environ.get("VR_STORED_PAIR_LIMIT", "250000000"))
# Stored-number check with matrix products (stored_residual) instead of exact summation per basis function.
STORED_FAST = os.environ.get("VR_STORED_FAST", "1") == "1"
# Temporary entries per tile while building the stored residual products.
STORED_TILE_PAIRS = 65_536
# Rows per block in the matrix products of the Krawczyk test (memory: a few arrays of block size x number of equations).
ROW_BLOCK = int(os.environ.get("VR_ROW_BLOCK", "512"))
# Largest system (equations x unknowns) the existence proof is attempted for. Memory grows about linearly:
# cube 71/15871 (sym6, 10590 x 10593 = 1.12e8) is proven in 8.5 minutes with a peak of 4 GB.
MAX_SYSTEM = float(os.environ.get("VR_MAX_SYSTEM", "3e8"))
INF = np.inf


# ---------------------------------------------------------------- rounding helpers


# On finite IEEE binary64 values, adding one to the bit pattern moves
# positive values up and negative values down. The arithmetic right shift
# gives 0 or -1, so OR with 1 gives the required step (+1 or -1).
# In round-to-nearest, adding +0 or subtracting from +0 maps either signed
# zero to +0 before stepping. Negation then gives dn(x) = -up(-x).
# Use nextafter directly for small inputs and limit the extra workspace
# for large matrices. Nonfinite values need nextafter's special cases.
def dn(a):
    if type(a) is np.ndarray and 2048 <= a.size <= 524288 and a.dtype == np.float64 and np.isfinite(a).all():
        bits = (0.0 - a).view(np.int64)
        return -(bits + ((bits >> 63) | 1)).view(np.float64)
    return np.nextafter(a, -INF)


def up(a):
    if type(a) is np.ndarray and 2048 <= a.size <= 524288 and a.dtype == np.float64 and np.isfinite(a).all():
        bits = (a + 0.0).view(np.int64)
        return (bits + ((bits >> 63) | 1)).view(np.float64)
    return np.nextafter(a, INF)


def gamma(k):
    """Upper bound of k u / (1 - k u), slightly enlarged."""
    return 1.01 * k * U / (1.0 - k * U)


def frac_lo(q):
    """Largest float that is <= the fraction q."""
    f = float(q)
    if Fraction(f) > q:
        f = float(dn(f))
    return f


def frac_hi(q):
    """Smallest float that is >= the fraction q."""
    f = float(q)
    if Fraction(f) < q:
        f = float(up(f))
    return f


def ab_bound(A, B, k):
    """Rigorous upper bound of |A| |B| (entrywise abs, float matrices) including its own rounding."""
    S = np.abs(A) @ np.abs(B)
    return up(S * (1.0 + gamma(k + 2)) + k * TINY)


def mm(A, B):
    """Enclosure of the exact product of float matrices: midpoint and radius."""
    k = A.shape[1] if A.ndim > 1 else A.shape[0]
    M = A @ B
    R = up(gamma(k) * ab_bound(A, B, k) + k * TINY)
    return M, R


def mm_iv(Am, Ar, B):
    """Enclosure of (Am +- Ar) B for a float matrix B: midpoint and radius."""
    k = Am.shape[1] if Am.ndim > 1 else Am.shape[0]
    M, R = mm(Am, B)
    R2 = up((np.abs(Ar) @ np.abs(B)) * (1.0 + gamma(k + 2)) + k * TINY)
    return M, up(R + R2)


def iv_mul(alo, ahi, blo, bhi):
    p1 = alo * blo
    p2 = alo * bhi
    p3 = ahi * blo
    p4 = ahi * bhi
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    return dn(lo), up(hi)


def midpoint(lo, hi):
    return 0.5 * lo + 0.5 * hi


def to_midrad(lo, hi):
    m = midpoint(lo, hi)
    r = up(np.maximum(up(hi - m), up(m - lo)))
    return m, r


# ---------------------------------------------------------------- Legendre values


_pt_cache = {}


def ratio_lo_hi(num, den):
    """Largest float <= num / den and smallest float >= num / den (integers, den > 0); same as frac_lo, frac_hi.

    Python's int / int is correctly rounded; one exact integer comparison decides the side."""
    h = num / den
    hn, hd = h.as_integer_ratio()
    cmp = hn * den - num * hd
    if cmp == 0:
        return h, h
    if cmp > 0:
        return float(dn(h)), h
    return h, float(up(h))


def legendre_point(q, n):
    """Exact P_k(q) and P_k'(q) for k = 0..n at a rational q, enclosed by floats: arrays (lo, hi) of shape (2, n+1).

    q is a float (a dyadic rational): with x = q 2^E an integer, Q_k = k! 2^(kE) P_k(q) satisfies the integer
    recurrence Q_(k+1) = (2k+1) x Q_k - k^2 2^(2E) Q_(k-1), and its derivative in x, Q'_k = k! 2^((k-1)E) P_k'(q),
    Q'_(k+1) = (2k+1) Q_k + (2k+1) x Q'_k - k^2 2^(2E) Q'_(k-1). One correctly rounded integer division per value
    (no fractions, no gcd). P_k(-q) = (-1)^k P_k(q) and P_k'(-q) = (-1)^(k+1) P_k'(q): one table per |q|."""
    key = (q, n)
    if key in _pt_cache:
        return _pt_cache[key]
    qa = abs(q)
    akey = (qa, n)
    if akey not in _pt_cache:
        num, den = qa.numerator, qa.denominator
        E = den.bit_length() - 1
        if den != 1 << E:
            raise ValueError("not dyadic")
        x = num
        sh = 2 * E
        Q = [1, x]
        D = [0, 1]
        for k in range(1, n):
            c = k * k
            Q.append((2 * k + 1) * x * Q[k] - ((c * Q[k - 1]) << sh))
            D.append((2 * k + 1) * Q[k] + (2 * k + 1) * x * D[k] - ((c * D[k - 1]) << sh))
        lo = np.empty((2, n + 1))
        hi = np.empty((2, n + 1))
        f = 1
        for k in range(n + 1):
            if k > 0:
                f *= k
            lo[0, k], hi[0, k] = ratio_lo_hi(Q[k], f << (k * E))
            if k == 0:
                lo[1, k] = hi[1, k] = 0.0
            else:
                # P_k' = Q'_k / (k! 2^((k-1)E))
                lo[1, k], hi[1, k] = ratio_lo_hi(D[k], f << ((k - 1) * E))
        _pt_cache[akey] = (lo, hi)
    lo, hi = _pt_cache[akey]
    if q < 0:
        sg = np.array([[(-1) ** k for k in range(n + 1)], [(-1) ** (k + 1) for k in range(n + 1)]], dtype=float)
        # negation is exact; the bounds swap where the sign is negative
        nlo = np.where(sg > 0, lo, -hi)
        nhi = np.where(sg > 0, hi, -lo)
        lo, hi = nlo, nhi
    _pt_cache[key] = (lo, hi)
    return lo, hi


_bd_cache = {}


def legendre_bounds(R, n):
    """Upper bounds of max |P_k'| and max |P_k''| on |t| <= R (R >= 1 a float): array shape (2, n+1)."""
    key = (R, n)
    if key in _bd_cache:
        return _bd_cache[key]
    q = Fraction(R)
    P = [Fraction(1), q]
    D = [Fraction(0), Fraction(1)]
    E = [Fraction(0), Fraction(0)]
    for k in range(1, n):
        P.append(((2 * k + 1) * q * P[k] - k * P[k - 1]) / (k + 1))
        D.append(D[k - 1] + (2 * k + 1) * P[k])
        E.append(E[k - 1] + (2 * k + 1) * D[k])
    out = np.array([[frac_hi(v) for v in D[:n + 1]], [frac_hi(v) for v in E[:n + 1]]])
    _bd_cache[key] = out
    return out


def coord_tables(dom, n, c0, cr):
    """Enclosures of P_k(t) and dP_k/dx over the boxes c0 +- cr of one coordinate (arrays over points).

    Returns (Plo, Phi, Dlo, Dhi), each of shape (n+1, number of points)."""
    s = 1.0 if dom in LEGENDRE else 2.0
    npt = len(c0)
    Plo = np.empty((n + 1, npt))
    Phi = np.empty((n + 1, npt))
    Dlo = np.empty((n + 1, npt))
    Dhi = np.empty((n + 1, npt))
    for i in range(npt):
        x = Fraction(float(c0[i]))
        t = x if dom in LEGENDRE else 2 * x - 1
        lo, hi = legendre_point(t, n)
        rho = float(up(s * float(cr[i])))
        if rho > 0:
            R = max(1.0, float(up(frac_hi(abs(t)) + rho)))
            bd = legendre_bounds(R, n)
            wP = up(rho * bd[0])
            wD = up(rho * bd[1])
        else:
            wP = np.zeros(n + 1)
            wD = np.zeros(n + 1)
        Plo[:, i] = dn(lo[0] - wP)
        Phi[:, i] = up(hi[0] + wP)
        Dlo[:, i] = dn(s * dn(lo[1] - wD))
        Dhi[:, i] = up(s * up(hi[1] + wD))
    return Plo, Phi, Dlo, Dhi


# ---------------------------------------------------------------- orthogonal basis on the simplex (Dubiner / PKD)
#
# On the unit triangle psi_ij = q_i(A, S) * P_j^(2i+1,0)(2y - 1) with A = 2x + y - 1, S = 1 - y, and
# on the unit tetrahedron psi_ijk = q_i(A1, S1) * h_ij(A2, S2) * P_k^(2i+2j+2,0)(2z - 1) with
# A1 = 2x + y + z - 1, S1 = 1 - y - z, A2 = 2y + z - 1, S2 = 1 - z.
# q_i(A, S) = S^i P_i(A / S) and h_ij(A, S) = S^j P_j^(2i+1,0)(A / S) are homogeneous polynomials.
# The products are orthogonal on the simplex, so the integral is the volume for the constant and 0 otherwise.
# Values at the box centres are computed exactly (fractions), with exact first and second derivatives.
# Over a box the values and gradients are enclosed by a second-order Taylor form whose remainder is bounded
# by interval enclosures of the third derivatives (interval three-term recurrences over the box).


def pkd_index_maps(dom, idx):
    """Positions of the factors of every basis function in the factor tables."""
    if dom == "triangle":
        return dict(i=np.array([a[0] for a in idx]), r=np.array(list(range(len(idx)))))
    ij = sorted(set((a[0], a[1]) for a in idx))
    pos_ij = {v: k for k, v in enumerate(ij)}
    mk = sorted(set((a[0] + a[1], a[2]) for a in idx))
    pos_mk = {v: k for k, v in enumerate(mk)}
    # Only these degrees need correctly rounded quotients. Intermediate recurrence
    # terms stay exact integers, even when their quotients are skipped.
    def degrees(pairs):
        groups = {}
        for family, degree in pairs:
            groups.setdefault(family, []).append(degree)
        return groups

    return dict(i=np.array([a[0] for a in idx]), ij=ij, mk=mk,
                h_degrees=degrees(ij), r_degrees=degrees(mk),
                h=np.array([pos_ij[(a[0], a[1])] for a in idx]), r=np.array([pos_mk[(a[0] + a[1], a[2])] for a in idx]))


_tab_cache = {}


def pkd_factor_tables(dom, n, idx, maps, c0, cq=None, order=2):
    """Exact factor values (and partial derivatives) at the box centres, enclosed by floats (cached).

    The centres are the float rows of c0, or the dyadic rationals cq (list over points of lists of Fractions)
    if given. Every table is a pair (lo, hi) of arrays with one column per point."""
    if cq is None:
        key = (dom, n, tuple(idx), c0.tobytes())
    else:
        key = (dom, n, tuple(idx), tuple(tuple(r) for r in cq))
    key += (order,)
    if key not in _tab_cache:
        maps = dict(maps, order=order)
        _tab_cache.clear()
        _tab_cache[key] = _pkd_factor_tables(dom, n, idx, maps, c0, cq)
    return _tab_cache[key]


def dyadic(q):
    """Integer numerator and binary exponent E of a dyadic rational q = num / 2^E."""
    den = q.denominator
    E = den.bit_length() - 1
    if den != 1 << E:
        raise ValueError("not dyadic")
    return q.numerator, E


_COEFF_CACHE = {}


def _jacobi_coeffs(alpha, N):
    """Coefficient tables a2[m], a3[m], c[m] (m = 0..N - 1; entry 0 unused) and the denominators K[m] (m = 0..N) of the
    integer recurrences of homog_jacobi_int / homog_jacobi_raw. They depend only on alpha and m, not on the node,
    so they are computed once per alpha and reused (exact integers, same values as computing them in the loop).
    Returns (a1, a2, a3, c, K); the lists may be longer than N."""
    t = _COEFF_CACHE.get(alpha)
    if t is not None and len(t[4]) > N:
        return t
    M = max(N, 2 * (t[4].__len__() if t else 0), 16)
    a1t = [0]
    a2t = [0]
    a3t = [0]
    ct = [0]
    K = [1, 1]
    for m in range(1, M):
        a1 = 2 * (m + 1) * (m + alpha + 1) * (2 * m + alpha)
        a2t.append((2 * m + alpha + 1) * alpha * alpha)
        a3t.append((2 * m + alpha) * (2 * m + alpha + 1) * (2 * m + alpha + 2))
        a4 = 2 * (m + alpha) * m * (2 * m + alpha + 2)
        ct.append(a4 * (2 * (m) * (m + alpha) * (2 * m + alpha - 2) if m >= 2 else 1))
        a1t.append(a1)
        K.append(K[m] * a1)
    t = (a1t, a2t, a3t, ct, K)
    _COEFF_CACHE[alpha] = t
    return t


def homog_jacobi_int(alpha, A, S, N, s_partials=True, order=2, degrees=None):
    """H_m = S^m P_m^(alpha,0)(A / S) and its partials up to order 2 in A and S, m = 0..N, for dyadic A and S.

    Exact integer recurrences with a common denominator, then one correctly rounded division per value
    (Python int / int is correctly rounded). Returns 6 lists of floats: H, HA, HS, HAA, HAS, HSS.
    With s_partials=False the partials in S are skipped (HS, HAS, HSS are None); H, HA and HAA
    come from the same recurrences and are the same floats. Omitted derivatives and unrequested
    degrees have None entries."""
    an, ea = dyadic(A)
    sn, es = dyadic(S)
    E = max(ea, es)
    a = an << (E - ea)
    s = sn << (E - es)
    G = [2, (alpha + 2) * a + alpha * s]
    GA = [0, alpha + 2]
    GS = [0, alpha]
    GAA = [0, 0]
    GAS = [0, 0]
    GSS = [0, 0]
    # For S > 0 use Euler's identity for homogeneous polynomials.
    # Work with numerators only until the final correctly rounded quotient.
    # For S <= 0 keep the direct recurrence (including signed zero).
    euler = s_partials and s > 0 and order > 0
    ss = s * s
    # The final factor has S = 1, hence s² = 2^(2E). Shift after
    # multiplying by the short coefficient instead of a large power of two.
    unit = sn == 1 and es == 0
    sh = 2 * E
    a1t, a2t, a3t, cst, K = _jacobi_coeffs(alpha, N)
    for m in range(1, N):
        a2 = a2t[m]
        a3 = a3t[m]
        cs = cst[m] if unit else cst[m] * ss
        lin = a2 * s + a3 * a
        g0 = G[m]
        g1 = G[m - 1]
        G.append(lin * g0 - ((cs * g1 << sh) if unit else cs * g1))
        if order == 0:
            continue
        ga0, ga1 = GA[m], GA[m - 1]
        GA.append(a3 * g0 + lin * ga0 - ((cs * ga1 << sh) if unit else cs * ga1))
        if order == 2:
            GAA.append(2 * a3 * ga0 + lin * GAA[m] - ((cs * GAA[m - 1] << sh) if unit else cs * GAA[m - 1]))
        if s_partials and not euler:
            gs0 = GS[m]
            gs1 = GS[m - 1]
            GS.append(a2 * g0 + lin * gs0 - cst[m] * (2 * s * g1 + ss * gs1))
            if order == 2:
                GAS.append(a3 * gs0 + a2 * ga0 + lin * GAS[m] - cst[m] * (2 * s * ga1 + ss * GAS[m - 1]))
                GSS.append(2 * a2 * gs0 + lin * GSS[m] - cst[m] * (2 * g1 + 4 * s * gs1 + ss * GSS[m - 1]))
    if degrees is None:
        degrees = range(N + 1)
    if euler:
        # S H_S = m H - A H_A. Differentiating gives
        # S H_AS = (m-1) H_A - A H_AA and S H_SS = (m-1) H_S - A H_AS.
        # With a = A 2^E and s = S 2^E, these store s*GS, s*GAS and
        # s^2*GSS in the original integer scaling. Divide only at output.
        GS = [None] * (N + 1)
        if order == 2:
            GAS = [None] * (N + 1)
            GSS = [None] * (N + 1)
        for m in degrees:
            GS[m] = m * G[m] - a * GA[m]
            if order == 2:
                GAS[m] = (m - 1) * GA[m] - a * GAA[m]
                GSS[m] = (m - 1) * GS[m] - a * GAS[m]
    out = []
    for Gx, derivative in ((G, 0), (GA, 1), (GS, 1), (GAA, 2), (GAS, 2), (GSS, 2)):
        if derivative > order or (not s_partials and Gx is not G and Gx is not GA and Gx is not GAA):
            out.append(None)
            continue
        scale = 1
        if euler:
            if Gx is GS or Gx is GAS:
                scale = s
            elif Gx is GSS:
                scale = ss
        vals = [None] * (N + 1)
        # Derivatives above the polynomial degree vanish identically.
        # Fold the factor of two into the denominator shift.
        if scale == 1:
            for m in degrees:
                vals[m] = Gx[m] / (K[m] << ((m - derivative) * E + 1)) if m >= derivative else 0.0
        else:
            for m in degrees:
                vals[m] = Gx[m] / ((K[m] * scale) << ((m - derivative) * E + 1)) if m >= derivative else 0.0
        out.append(vals)
    return out


# Keep the recurrence short even when a degree-57 value would require
# thousands of bits. The fixed-point result is used only if both error
# endpoints give the same correctly rounded binary64 value.
_FIXED_BITS = 288
_FIXED_N = 72


@lru_cache(maxsize=160)
def _fixed_jacobi_coeffs(alpha):
    """Integer coefficients and absolute error bounds in units of 2^-_FIXED_BITS."""
    a1t, a2t, a3t, _, _ = _jacobi_coeffs(alpha, _FIXED_N)
    coeff = []
    err = [0, 0]
    for m in range(1, _FIXED_N):
        a1, a2, a3 = a1t[m], a2t[m], a3t[m]
        a4 = 2 * (m + alpha) * m * (2 * m + alpha + 2)
        coeff.append((a1, a2, a3, a4))
        # Bound H, H_A and H_AA together. |A|, S <= 1, so |L| <= a2+a3.
        # Differentiating L H adds at most 2 a3 times the previous error.
        # The single floor after division adds less than one unit.
        err.append(1 + ((a2 + 3 * a3) * err[m] + a4 * err[m - 1]) // a1)
    # Euler's identities below each amplify error by at most
    # 2*(N+1)+1 including the floor (S >= 1/2, nonzero error bound
    # >= 1). H_SS requires two applications. The starting degrees
    # with zero error are represented exactly.
    assert (2 * (_FIXED_N + 1) + 1) ** 2 <= 1 << 15
    return coeff, [e << 15 for e in err]


@lru_cache(maxsize=32)
def _fixed_scales(k):
    # Homogeneous degree m-d for the derivative of order d. Every scale
    # actually used is an exact normal binary64 power of two.
    return [math.ldexp(1.0, -_FIXED_BITS - m * k) for m in range(_FIXED_N + 1)]


def _fixed_jacobi(alpha, a, s, E, N, s_partials, order, degrees, k):
    """Certify rounding at A=a/2^E, S=s/2^E, then undo the input scaling by 2^k.

    Return None on any ambiguous quotient. In particular, near a zero or
    rounding boundary the caller can always use the exact integer recurrence.
    """
    bits = _FIXED_BITS
    G = [1 << bits, ((alpha + 2) * a + alpha * s) << (bits - E - 1)]
    GA = [0, (alpha + 2) << (bits - 1)]
    GAA = [0, 0]
    ss = s * s
    shift = 2 * E
    coeff, err = _fixed_jacobi_coeffs(alpha)
    for m in range(1, N):
        a1, a2, a3, a4 = coeff[m - 1]
        lin = (a2 * s + a3 * a) << E
        cs = a4 * ss
        # For integer b and positive a1, (floor(x)+b)//a1 equals
        # floor((x+b)/a1), including for negative x.
        g = G[m]
        G.append(((lin * g - cs * G[m - 1]) >> shift) // a1)
        if order:
            ga = GA[m]
            GA.append((((lin * ga - cs * GA[m - 1]) >> shift) + a3 * g) // a1)
            if order == 2:
                GAA.append((((lin * GAA[m] - cs * GAA[m - 1]) >> shift) + 2 * a3 * ga) // a1)
    if degrees is None:
        degrees = range(N + 1)
    GS = GAS = GSS = None
    if order and s_partials:
        GS = [None] * (N + 1)
        if order == 2:
            GAS = [None] * (N + 1)
            GSS = [None] * (N + 1)
        for m in degrees:
            GS[m] = ((m * G[m] << E) - a * GA[m]) // s
            if order == 2:
                GAS[m] = (((m - 1) * GA[m] << E) - a * GAA[m]) // s
                GSS[m] = (((m - 1) * GS[m] << E) - a * GAS[m]) // s

    # H_m is an integer combination of products of m factors (A +/- S)/2.
    # Differentiation replaces factors by +-1/2. Up through this degree
    # all values (including derivatives) therefore fit the grid exactly.
    exact_until = bits // (E + 1)
    # Monotonicity of rounding certifies the exact value if the integer
    # endpoints round identically. Multiplication by the normal power of
    # two below is then exact. There is ample exponent range at the top
    # as well. The sum of absolute binomial coefficients is at most
    # 2^(alpha+2m), with at most m^2 from differentiating twice.
    scales = _fixed_scales(k)
    out = []
    for d, arr in ((0, G), (1, GA), (1, GS), (2, GAA), (2, GAS), (2, GSS)):
        if d > order or arr is None:
            out.append(None)
            continue
        vals = [None] * (N + 1)
        for m in degrees:
            x = arr[m]
            if m <= exact_until:
                vals[m] = float(x) * scales[m - d] if m >= d else 0.0
            else:
                e = err[m]
                f = float(x - e)
                if f != float(x + e):
                    return None
                vals[m] = f * scales[m - d]
        out.append(vals)
    return out


def _tetra_jacobi(alpha, A, S, N, s_partials=True, order=2, degrees=None):
    """Return exactly the same floats as homog_jacobi_int, with a bounded precision fast path."""
    if 8 <= N <= _FIXED_N and 0 <= alpha <= 2 * _FIXED_N + 2:
        an, ea = dyadic(A)
        sn, es = dyadic(S)
        E = max(ea, es)
        a = an << (E - ea)
        s = sn << (E - es)
        # Normalize both arguments by the same power of two, so
        # 1/2 <= S <= 1. Require three initial degrees to fit the grid
        # and guard against underflow when scaling back.
        k = max(0, E - s.bit_length())
        if (3 * (E + 1) <= _FIXED_BITS and abs(a) <= s and 0 < s <= 1 << E
                and _FIXED_BITS + k * N <= 1022):
            result = _fixed_jacobi(alpha, a, s, E - k, N, s_partials, order, degrees, k)
            if result is not None:
                return result
    return homog_jacobi_int(alpha, A, S, N, s_partials, order, degrees)


# Number of worker processes for the exact factor tables (set by --jobs; 1 = no pool).
JOBS = 1
# The pool pays off only above this many points.
POOL_MIN_POINTS = 64


def _pkd_factor_tables(dom, n, idx, maps, c0, cq=None, store=None):
    npt = c0.shape[0]
    if cq is None:
        rows = [tuple(float(v) for v in c0[p]) for p in range(npt)]
    else:
        rows = [tuple(cq[p]) for p in range(npt)]
    # The last factor depends only on the last coordinate (t = 2 z - 1, or 2 y - 1 in the triangle), and in the
    # bulk of the check it is the most expensive part. Nodes of a symmetric rule repeat these coordinates, so every
    # distinct value is computed once and shared (the same exact numbers as computing it per node).
    last = [r[1] if dom == "triangle" else r[2] for r in rows]
    keys = sorted(set(last))
    tjobs = [(dom, n, idx, maps, k) for k in keys]
    # In a full tetrahedral orbit, swapping x with the omitted barycentric
    # coordinate leaves (y, z) unchanged. Only the Q factor then differs.
    # Group the actual coordinates, including exact dyadic centres when given.
    if dom == "tetra":
        first = {}
        owner = [first.setdefault(r[1:], p) for p, r in enumerate(rows)]
    else:
        owner = range(npt)
    pjobs = [(dom, n, idx, maps, r, owner[p] == p) for p, r in enumerate(rows)]
    if JOBS > 1 and npt >= POOL_MIN_POINTS:
        import concurrent.futures
        with concurrent.futures.ProcessPoolExecutor(max_workers=JOBS) as pool:
            tparts = list(pool.map(_pkd_t_part, tjobs, chunksize=max(1, len(tjobs) // (4 * JOBS))))
            pparts = list(pool.map(_pkd_point_part, pjobs, chunksize=max(1, npt // (4 * JOBS))))
    else:
        tparts = [_pkd_t_part(job) for job in tjobs]
        pparts = [_pkd_point_part(job) for job in pjobs]
    tpart = dict(zip(keys, tparts))
    cols = []
    for p in range(npt):
        col = dict(pparts[owner[p]])
        if owner[p] != p:
            col.update(pparts[p])  # Replace Q and its derivatives, keeping H.
        col.update(tpart[last[p]])
        cols.append(col)
    # Every quotient is correctly rounded, so a single step outward encloses it.
    tabs = {}
    for key in cols[0]:
        f = np.array([cols[p][key] for p in range(npt)], dtype=float).T
        if store is not None:
            store[key][:] = f
        tabs[key] = (dn(f), up(f))
    return tabs


def _pkd_t_part(job):
    """Factor values that depend only on the last coordinate tv (a worker job): rv, rd, r2."""
    dom, n, idx, maps, tv = job
    t = 2 * Fraction(tv) - 1
    rv = []
    rd = []
    r2 = []
    cache = {}
    if dom == "triangle":
        pairs = [(a[0], 2 * a[0] + 1, a[1]) for a in idx]
    else:
        pairs = [(m, 2 * m + 2, k) for m, k in maps["mk"]]
    order = maps.get("order", 2)
    jacobi = _tetra_jacobi if dom == "tetra" else homog_jacobi_int
    for m, alpha, k in pairs:
        if m not in cache:
            degrees = maps["r_degrees"][m] if dom == "tetra" else None
            limit = degrees[-1] if degrees else n - m
            cache[m] = jacobi(alpha, t, Fraction(1), limit, False, order, degrees)
        H, HA, HS, HAA, HAS, HSS = cache[m]
        rv.append(H[k])
        if order:
            rd.append(2 * HA[k])
        if order == 2:
            r2.append(4 * HAA[k])
    return {key: values for key, values in (("rv", rv), ("rd", rd), ("r2", r2)) if values}


def _pkd_point_part(job):
    """Factor values of one point that do not depend on the last coordinate alone (a worker job)."""
    dom, n, idx, maps, row, need_h = job
    x = [Fraction(v) for v in row]
    if dom == "triangle":
        A = 2 * x[0] + x[1] - 1
        S = 1 - x[1]
        q, qA, qS, qAA, qAS, qSS = homog_jacobi_int(0, A, S, n)
        return dict(q=q, qA=qA, qS=qS, qAA=qAA, qAS=qAS, qSS=qSS)
    A1 = 2 * x[0] + x[1] + x[2] - 1
    S1 = 1 - x[1] - x[2]
    order = maps.get("order", 2)
    q = _tetra_jacobi(0, A1, S1, n, order=order)
    result = {key: values for key, values in zip(("q", "qA", "qS", "qAA", "qAS", "qSS"), q)
              if values is not None}
    if not need_h:
        return result
    A2 = 2 * x[1] + x[2] - 1
    S2 = 1 - x[2]
    # The groups follow sorted (i,j) order, exactly the layout of maps["h"].
    for i, degrees in maps["h_degrees"].items():
        h = _tetra_jacobi(2 * i + 1, A2, S2, degrees[-1], order=order, degrees=degrees)
        for key, values in zip(("hv", "hA", "hS", "hAA", "hAS", "hSS"), h):
            if values is not None:
                result.setdefault(key, []).extend(values[j] for j in degrees)
    return result


def iv_add(a, b):
    return dn(a[0] + b[0]), up(a[1] + b[1])


def iv_sub(a, b):
    return dn(a[0] - b[1]), up(a[1] - b[0])


def iv_take(t, rows):
    return t[0][rows], t[1][rows]


def iv_m(a, b):
    return iv_mul(a[0], a[1], b[0], b[1])


def iv_2(a):
    return 2.0 * a[0], 2.0 * a[1]


ORDERS = [(p, q) for t in range(4) for p in range(t + 1) for q in [t - p]]


def iv_lin(c0, cr, coef, const):
    """Interval of the linear form const + sum coef[c] x_c over the boxes c0 +- cr."""
    lo = np.full(c0.shape[0], float(const))
    hi = lo.copy()
    for c, a in enumerate(coef):
        if a == 0:
            continue
        xl = dn(c0[:, c] - cr[:, c])
        xh = up(c0[:, c] + cr[:, c])
        tl = np.minimum(a * xl, a * xh)
        th = np.maximum(a * xl, a * xh)
        lo = dn(lo + tl)
        hi = up(hi + th)
    return lo, hi


def homog_jacobi_box(alpha, A, S, N, s_partials=True, limits=None):
    """Interval enclosures of all partial derivatives of order <= 3 (in A and S) of
    H_m = S^m P_m^(alpha,0)(A / S), m = 0..N, for interval arguments A and S.

    Returns a dict (p, q) -> list over m of (lo, hi). Plain interval arithmetic: the result is
    rigorous but wider than the true range; it is only used for the third-order remainder.
    For a column of alpha values, optional nonincreasing limits give each family's last
    requested degree. At degree m >= 2 the table contains only families reaching m."""
    # A column of alpha values evaluates independent families in parallel.
    one = np.ones(np.broadcast_shapes(np.shape(alpha), A[0].shape))
    zero = np.zeros_like(one)
    # With S constant, only pure A derivatives enter the chain rule.
    orders = ORDERS if s_partials else [(p, 0) for p in range(4)]
    H = {o: [(zero, zero)] for o in orders}
    H[(0, 0)] = [(one, one)]
    if N >= 1:
        h1 = iv_add((dn((alpha + 2) * A[0] / 2), up((alpha + 2) * A[1] / 2)), (dn(alpha * S[0] / 2), up(alpha * S[1] / 2)))
        for o in orders:
            H[o].append((zero, zero))
        H[(0, 0)][1] = h1
        H[(1, 0)][1] = (one * (alpha + 2) / 2, one * (alpha + 2) / 2)
        if s_partials:
            H[(0, 1)][1] = (one * alpha / 2, one * alpha / 2)
    S2 = iv_mul(S[0], S[1], S[0], S[1])
    S2x = (dn(2 * S[0]), up(2 * S[1]))

    # For degree m+1, the active families form a prefix of both previous
    # tables. Slice views of that prefix without modifying the saved rows.
    def term(order, degree):
        lo, hi = H[order][degree]
        if limits is None:
            return lo, hi
        return lo[:active], hi[:active]

    for m in range(1, N):
        if limits is not None:
            active = np.count_nonzero(limits > m)
            alpha = alpha[:active]
        a1 = np.asarray(2 * (m + 1) * (m + alpha + 1) * (2 * m + alpha), dtype=float)
        a2 = np.asarray((2 * m + alpha + 1) * alpha * alpha, dtype=float)
        a3 = np.asarray((2 * m + alpha) * (2 * m + alpha + 1) * (2 * m + alpha + 2), dtype=float)
        a4 = np.asarray(2 * (m + alpha) * m * (2 * m + alpha + 2), dtype=float)
        L = iv_add((dn(a2 * S[0]), up(a2 * S[1])), (dn(a3 * A[0]), up(a3 * A[1])))
        for p, q in orders:
            t = iv_mul(L[0], L[1], *term((p, q), m))
            if p > 0:
                v = term((p - 1, q), m)
                t = iv_add(t, (dn(p * a3 * v[0]), up(p * a3 * v[1])))
            if q > 0:
                v = term((p, q - 1), m)
                t = iv_add(t, (dn(q * a2 * v[0]), up(q * a2 * v[1])))
            b = iv_mul(S2[0], S2[1], *term((p, q), m - 1))
            if q > 0:
                v = term((p, q - 1), m - 1)
                b = iv_add(b, iv_mul(dn(q * S2x[0]), up(q * S2x[1]), v[0], v[1]))
            if q > 1:
                v = term((p, q - 2), m - 1)
                b = iv_add(b, (dn(q * (q - 1) * v[0]), up(q * (q - 1) * v[1])))
            t = iv_sub(t, (dn(a4 * b[0]), up(a4 * b[1])))
            H[(p, q)].append((dn(t[0] / a1), up(t[1] / a1)))
    return H


def absb(t):
    return np.maximum(np.abs(t[0]), np.abs(t[1]))


def factor_box_bounds(H, rows, ga, gs, cr):
    """Abs bounds over the boxes of a factor F(A, S) and its directional derivatives.

    Returns P0, Pc (list over c of |dF/dx_c|), P1 = sum_e |dF/dx_e| rho_e, P2 = D^2F[rho, rho] bound,
    Pch (list over c of sum_e |d2F/dx_c dx_e| rho_e) and Pchh (list over c of the third-order bound)."""
    d = cr.shape[1]
    def g(o):
        if o not in H:
            # S is constant for the final factor. Its omitted partials
            # would all be multiplied by zero in the expressions below.
            assert o[1] and not any(gs)
            return 0.0
        return np.array([absb(H[o][m]) for m in rows])
    F0 = g((0, 0))
    FA = g((1, 0))
    FS = g((0, 1))
    FAA = g((2, 0))
    FAS = g((1, 1))
    FSS = g((0, 2))
    FAAA = g((3, 0))
    FAAS = g((2, 1))
    FASS = g((1, 2))
    FSSS = g((0, 3))
    al = sum(abs(ga[c]) * cr[:, c] for c in range(d))[None, :]
    si = sum(abs(gs[c]) * cr[:, c] for c in range(d))[None, :]
    P1 = FA * al + FS * si
    P2 = FAA * al * al + 2 * FAS * al * si + FSS * si * si
    Pc = [FA * abs(ga[c]) + FS * abs(gs[c]) for c in range(d)]
    Pch = [abs(ga[c]) * (FAA * al + FAS * si) + abs(gs[c]) * (FAS * al + FSS * si) for c in range(d)]
    Pchh = [abs(ga[c]) * (FAAA * al * al + 2 * FAAS * al * si + FASS * si * si) + abs(gs[c]) * (FAAS * al * al + 2 * FASS * al * si + FSSS * si * si) for c in range(d)]
    return F0, Pc, P1, P2, Pch, Pchh


# Limit expanded PKD products independently of the point block size.
PKD_TILE_PAIRS = 32_768


def triangle_markov_remainders(idx, c0, cr, crb):
    """Certified PKD remainder bounds on a slightly enlarged unit triangle.

    This is an alternative to interval Jacobi recurrences, whose dependency
    blow-up is particularly severe near the edges at high degree. For each
    triangle PKD polynomial p=psi_ij, k=i+j, its exact squared L2 norm is
    1/((2*i+1)*(2*k+2)) <= 1/2 = area(T), by the Duffy substitution and
    Jacobi orthogonality.

    For k>=1, let M=max_T |p| at x*. On every segment from x* to y in T,
    univariate Markov's inequality on [0,1] bounds the t derivative by
    2*k**2*M. At t=1/(4*k**2), therefore, |p|>=M/2 on the homothetic
    triangle x*+t*(T-x*). Integrating p**2 there gives M<=8*k**2.

    Let T' be T dilated about its centroid by lambda=1+2**-24. Every point
    of T' is c+lambda*(y-c) for some y in T. The Taylor expansion at t=1
    of p(c+t*(y-c)), using iterated Markov derivatives on [0,1], bounds
    |p| on T' by M*sum((2*k**2*(lambda-1))**r/r!). For k<=256 this is
    <2*M (the geometric series has ratio at most 1/128). A box with all
    three barycentric coordinates >=-2**-26 is contained in T', whose
    minimum barycentric coordinate is -(lambda-1)/3.

    At any x in T', the directional derivatives along v-x, for each vertex
    v of T', are bounded by 2*k**2*max_T'|p| by Markov on the segments.
    Taking differences of the two relevant vertex directions gives the
    Cartesian partial derivatives, bounded by 4*k**2*max_T'|p|/lambda.
    Iterating on the derivative polynomials thus bounds every second and
    third Cartesian partial by 256*k**6 and 1024*k**8, respectively.
    Contract with h twice using (sum |h_c|)**2 <= (sum cr_c)**2. The
    third-derivative bound holds for either remaining Cartesian index.
    No approximation of the point-centre values or derivatives is made.
    """
    # Convert NumPy indices to Python integers before forming k**8.
    degrees = [sum(map(int, a)) for a in idx]
    if max(degrees, default=0) > 256 or not (np.isfinite(c0).all() and np.isfinite(crb).all()):
        return None
    if np.any(cr < 0) or np.any(crb < cr) or not np.isfinite(cr).all():
        return None
    if (np.any(dn(c0 - crb) < -2.0 ** -26)
            or np.any(iv_lin(c0, crb, (-1, -1), 1)[0] < -2.0 ** -26)):
        return None
    # The integer coefficients and all nonnegative products are rounded up.
    # Use exact zero bounds when the derivative is identically zero.
    b2 = np.array([frac_hi(Fraction(256 * k ** 6)) if k >= 2 else 0.0 for k in degrees])
    b3 = np.array([frac_hi(Fraction(1024 * k ** 8)) if k >= 3 else 0.0 for k in degrees])
    rho = up(cr[:, 0] + cr[:, 1])
    rho2 = up(rho * rho)
    r2 = up(b2[:, None] * rho2[None, :])
    r3 = up(b3[:, None] * rho2[None, :])
    r2[b2 == 0] = 0.0
    r3[b3 == 0] = 0.0
    return r2, [r3, r3]


def pkd_remainders(dom, n, idx, maps, c0, cr, crb=None):
    """Rigorous bounds of the second-order Taylor remainders over the boxes, per basis function and point:
    R2 >= |D^2 psi[h, h]| and R3[c] >= |d/dx_c D^2 psi[h, h]| for all |h_e| <= cr_e and all points of the box.

    The derivatives are enclosed over the boxes c0 +- crb (crb = cr if not given); crb >= cr lets the box
    contain a centre that is not the float c0 (a double-word centre), while the steps h stay bounded by cr."""
    d = DIM[dom]
    if crb is None:
        crb = cr
    # Preserve the ordinary low-degree path. At high degrees and sufficiently
    # near the triangle, the proven polynomial bound avoids catastrophic
    # interval-dependency growth of the recurrence, including at the edges.
    if dom == "triangle" and n >= 128:
        markov = triangle_markov_remainders(idx, c0, cr, crb)
        if markov is not None:
            return markov
    unit = (np.ones(c0.shape[0]), np.ones(c0.shape[0]))
    facs = []
    if dom == "triangle":
        A = iv_lin(c0, crb, (2, 1), -1)
        S = iv_lin(c0, crb, (0, -1), 1)
        T = iv_lin(c0, crb, (0, 2), -1)
        Hq = homog_jacobi_box(0, A, S, n)
        facs.append(factor_box_bounds(Hq, [a[0] for a in idx], (2, 1), (0, -1), cr))
        cache = {}
        rows = []
        for a in idx:
            if a[0] not in cache:
                cache[a[0]] = homog_jacobi_box(2 * a[0] + 1, T, unit, n - a[0])
        # gather the r-factor bounds basis by basis
        parts = [factor_box_bounds(cache[a[0]], [a[1]], (0, 2), (0, 0), cr) for a in idx]
        facs.append(tuple(np.concatenate([pt[k] for pt in parts]) if not isinstance(parts[0][k], list) else [np.concatenate([pt[k][c] for pt in parts]) for c in range(d)] for k in range(6)))
    else:
        A1 = iv_lin(c0, crb, (2, 1, 1), -1)
        S1 = iv_lin(c0, crb, (0, -1, -1), 1)
        A2 = iv_lin(c0, crb, (0, 2, 1), -1)
        S2 = iv_lin(c0, crb, (0, 0, -1), 1)
        T = iv_lin(c0, crb, (0, 0, 2), -1)
        Hq = homog_jacobi_box(0, A1, S1, n)
        # Q depends only on i, so form each bound once before indexing by row.
        qb = factor_box_bounds(Hq, range(n + 1), (2, 1, 1), (0, -1, -1), cr)

        def family_bounds(groups, offset, A, S, ga, gs):
            # Equal centres alone are insufficient here. Compare both argument
            # intervals and all radii entering the directional derivatives.
            # The omitted coordinates have zero coefficients in ga and gs.
            rho = cr
            inverse = None
            if len(cr) > 1 and np.isfinite(cr).all() and not np.signbit(cr).any():
                active = [cr[:, c] for c in range(d) if ga[c] or gs[c]]
                columns = np.column_stack((*A, *S, *active)).view(np.uint64)
                _, keep, back = np.unique(columns, axis=0, return_index=True, return_inverse=True)
                # Expand the bounds only if sharing saves enough recurrence work.
                if len(keep) * 4 <= len(cr) * 3:
                    A = (A[0][keep], A[1][keep])
                    S = (S[0][keep], S[1][keep])
                    rho = cr[keep]
                    inverse = back.reshape(-1)
            # Process the longest families first. As each family finishes,
            # the recurrence drops its row. Limit the width for large point blocks.
            keys = sorted(groups, key=lambda k: groups[k][-1], reverse=True)
            width = max(8, min(64, 8192 // max(1, len(c0))))
            bounds = {}
            for start in range(0, len(keys), width):
                batch = keys[start:start + width]
                alpha = 2 * np.array(batch, dtype=float)[:, None] + offset
                limits = np.array([groups[k][-1] for k in batch])
                H = homog_jacobi_box(alpha, A, S, limits[0], s_partials=any(gs), limits=limits)
                for row, k in enumerate(batch):
                    degrees = groups[k]
                    part = {o: [(H[o][j][0][row], H[o][j][1][row]) for j in degrees] for o in H}
                    bounds[k] = factor_box_bounds(part, range(len(degrees)), ga, gs, rho)
            # Sorted families match the compact tables indexed by maps["h"] and maps["r"].
            parts = [bounds[k] for k in sorted(bounds)]

            def combine(rows):
                values = np.concatenate(rows)
                return values if inverse is None else np.take(values, inverse, axis=1)

            return tuple([combine([p[k][c] for p in parts]) for c in range(d)]
                         if isinstance(parts[0][k], list) else combine([p[k] for p in parts])
                         for k in range(6))

        hb = family_bounds(maps["h_degrees"], 1, A2, S2, (0, 2, 1), (0, 0, -1))
        rb = family_bounds(maps["r_degrees"], 2, T, unit, (0, 0, 2), (0, 0, 0))

        def gather(table, positions):
            return tuple([v[positions] for v in item] if isinstance(item, list)
                         else item[positions] for item in table)

        # Expand only the rows of the current tile. No reduction spans tiles.
        rows = max(1, PKD_TILE_PAIRS // max(1, len(c0)))
        out = np.empty((1 + d, len(idx), len(c0)))
        for start in range(0, len(idx), rows):
            block = slice(start, start + rows)
            facs = [gather(tab, maps[key][block]) for tab, key in zip((qb, hb, rb), ("i", "h", "r"))]
            r2, r3 = _remainder_products(dom, facs)
            out[0, block] = r2
            out[1:, block] = r3
        return out[0], list(out[1:])
    return _remainder_products(dom, facs)


def _remainder_products(dom, facs):
    """Apply the product rule to the factor bounds for matching basis rows."""
    d = DIM[dom]
    nf = len(facs)
    P0 = [f[0] for f in facs]
    Pc = [f[1] for f in facs]
    P1 = [f[2] for f in facs]
    P2 = [f[3] for f in facs]
    Pch = [f[4] for f in facs]
    Pchh = [f[5] for f in facs]

    # For two or three factors the product excluding a pair is either
    # one or the remaining factor. Reuse it without copying the whole block.
    single = [math.prod(P0[e] for e in range(nf) if e != f) for f in range(nf)]
    pair = {(f, g): P0[3 - f - g] if nf == 3 else 1.0
            for f in range(nf) for g in range(nf) if f != g}
    R2 = 0.0
    for f in range(nf):
        R2 = R2 + P2[f] * single[f]
        for g in range(nf):
            if g != f:
                R2 = R2 + P1[f] * P1[g] * pair[f, g]
    R3 = []
    for c in range(d):
        t = 0.0
        for f in range(nf):
            # Tetrahedral factor f depends only on coordinates f through 2.
            if dom == "tetra" and f > c:
                continue
            t = t + Pchh[f][c] * single[f]
            for g in range(nf):
                if g == f:
                    continue
                t = t + 2 * Pch[f][c] * P1[g] * pair[f, g]
                t = t + Pc[f][c] * P2[g] * pair[f, g]
                for k in range(nf):
                    if k != f and k != g:
                        t = t + Pc[f][c] * P1[g] * P1[k]
        R3.append(up(t * (1 + 64 * U)))
    return up(R2 * (1 + 64 * U)), R3


class _TetraCentre:
    """One proof's correctly rounded factors, shared by disjoint point blocks.

    On large symmetric rules the numerical correction often leaves the input
    unchanged. Compute through second order on the initial Jacobian pass,
    retaining one float per entry. Recreate both outward endpoints on demand.
    """
    def __init__(self, n, idx, npts):
        maps = pkd_index_maps("tetra", idx)
        self.n = n
        self.idx = tuple(idx)
        self.block_size = POINT_BLOCK
        self.coords = None
        self.ready = False
        self.layout = {}
        self.width = 0
        # Each entry records its derivative order and slice within a point.
        partials = (0, 1, 1, 2, 2, 2)
        for size, names, orders in (
            (n + 1, ("q", "qA", "qS", "qAA", "qAS", "qSS"), partials),
            (len(maps["ij"]), ("hv", "hA", "hS", "hAA", "hAS", "hSS"), partials),
            (len(maps["mk"]), ("rv", "rd", "r2"), (0, 1, 2)),
        ):
            for name, order in zip(names, orders):
                self.layout[name] = order, slice(self.width, self.width + size)
                self.width += size
        # Above the budget, reuse as many whole point blocks as fit.
        limit = (TETRA_CACHE_MIB << 20) // (8 * self.width)
        self.points = npts if npts <= limit else limit // POINT_BLOCK * POINT_BLOCK
        if self.points:
            from multiprocessing import RawArray
            self.data = RawArray("d", self.width * self.points)

    def prepare(self, c0):
        # Refinement may move the centre. Refill at the new coordinates,
        # typically during the residual pass before the box Jacobian.
        coords = c0[:self.points].tobytes()
        if coords != self.coords:
            self.ready = False
            self.coords = coords

    def factors(self, maps, c0, start, order):
        table = np.frombuffer(self.data, dtype=np.float64).reshape(-1, self.width)
        rows = table[start:start + len(c0)]
        if not self.ready:
            # No order restriction on the first pass. The box Jacobian
            # needs the second derivatives even if the current pass does not.
            store = {key: rows[:, sl].T for key, (_, sl) in self.layout.items()}
            return _pkd_factor_tables("tetra", self.n, self.idx, dict(maps, order=2), c0, store=store)
        return {key: (dn(rows[:, sl].T), up(rows[:, sl].T))
                for key, (derivative, sl) in self.layout.items() if derivative <= order}


def pkd_enclosure(par, n, c0, cr, want_grad, cq=None, crb=None, *, cache=None, start=0):
    """Enclosures of the PKD basis (rows) at the points (columns) and of their gradients over the boxes.

    The boxes are c0 +- cr, or, with cq (exact dyadic centres, Fractions) and crb, cq +- cr: the Taylor forms
    are then taken at cq, and the third derivatives in the remainder are enclosed over c0 +- crb, which must
    contain cq +- cr."""
    dom = par.dom
    d = DIM[dom]
    idx = par.idx
    maps = pkd_index_maps(dom, idx)
    # A point enclosure needs no Taylor remainder. Keep the same interval
    # products and their evaluation order for bit-identical endpoints.
    order = int(want_grad) if dom == "tetra" and not np.any(cr) else 2
    if cache is not None and start + len(c0) <= cache.points:
        tabs = cache.factors(maps, c0, start, order)
    else:
        tabs = pkd_factor_tables(dom, n, idx, maps, c0, cq, order)
    # Compute remainders before expanding the centre factors. Only the final
    # remainder bounds need to coexist with the gradient and Hessian arrays.
    remainder = None
    if np.any(cr.sum(axis=1) > 0):
        remainder = pkd_remainders(dom, n, idx, maps, c0, cr, crb)
    rows = max(1, PKD_TILE_PAIRS // max(1, len(c0)))
    if dom != "tetra" or len(idx) <= rows:
        return _pkd_rows(dom, maps, tabs, cr, want_grad, order, remainder)

    # Each basis row is independent. Tile only the algebra on the expanded
    # tables, keeping every point and every operation within a row in order.
    out = np.empty((1 + d * int(want_grad), 2, len(idx), len(c0)))
    for start in range(0, len(idx), rows):
        block = slice(start, start + rows)
        sub = {k: maps[k][block] for k in ("i", "h", "r")}
        bounds = None if remainder is None else (remainder[0][block], [v[block] for v in remainder[1]])
        val, grad = _pkd_rows(dom, sub, tabs, cr, want_grad, order, bounds)
        out[:, :, block] = [val] + grad
    return tuple(out[0]), [tuple(pair) for pair in out[1:]]


def _pkd_rows(dom, maps, tabs, cr, want_grad, order, remainder):
    """Combine pointwise PKD factors and optional Taylor bounds for one set of basis rows."""
    d = DIM[dom]
    qi = maps["i"]
    q = iv_take(tabs["q"], qi)
    if order == 0:
        h = iv_take(tabs["hv"], maps["h"])
        r = iv_take(tabs["rv"], maps["r"])
        return iv_m(iv_m(q, h), r), []
    qA = iv_take(tabs["qA"], qi)
    qS = iv_take(tabs["qS"], qi)
    if dom == "triangle":
        r = tabs["rv"]
        rd = tabs["rd"]
        val = iv_m(q, r)
        g = [iv_m(iv_2(qA), r), iv_add(iv_m(iv_sub(qA, qS), r), iv_m(q, rd))]
    else:
        h = iv_take(tabs["hv"], maps["h"])
        hA = iv_take(tabs["hA"], maps["h"])
        hS = iv_take(tabs["hS"], maps["h"])
        r = iv_take(tabs["rv"], maps["r"])
        rd = iv_take(tabs["rd"], maps["r"])
        qh = iv_m(q, h)
        hr = iv_m(h, r)
        val = iv_m(qh, r)
        qmS = iv_sub(qA, qS)
        common = iv_m(qmS, hr)
        g = [iv_m(iv_2(qA), hr),
             iv_add(common, iv_m(iv_m(q, iv_2(hA)), r)),
             iv_add(iv_add(common, iv_m(iv_m(q, iv_sub(hA, hS)), r)), iv_m(qh, rd))]
    # boxes: second-order Taylor form around the centre with the exact gradient and Hessian at the centre;
    # the remainder uses interval enclosures of the third derivatives over the boxes
    if remainder is not None:
        absv = lambda t: np.maximum(np.abs(t[0]), np.abs(t[1]))
        # factors: (abs value, abs partials in A and S, abs second partials, gradients of A and S)
        if dom == "triangle":
            facs = [(q, qA, qS, iv_take(tabs["qAA"], qi), iv_take(tabs["qAS"], qi), iv_take(tabs["qSS"], qi), (2, 1), (0, -1)),
                    (r, rd, None, tabs["r2"], None, None, (0, 1), None)]
        else:
            facs = [(q, qA, qS, iv_take(tabs["qAA"], qi), iv_take(tabs["qAS"], qi), iv_take(tabs["qSS"], qi), (2, 1, 1), (0, -1, -1)),
                    (h, hA, hS, iv_take(tabs["hAA"], maps["h"]), iv_take(tabs["hAS"], maps["h"]), iv_take(tabs["hSS"], maps["h"]), (0, 2, 1), (0, 0, -1)),
                    (r, rd, None, iv_take(tabs["r2"], maps["r"]), None, None, (0, 0, 1), None)]
        F = []
        G = []
        GR = []
        HR = []
        for fv, fA, fS, fAA, fAS, fSS, ga, gs in facs:
            F.append(absv(fv))
            vA = absv(fA)
            vS = absv(fS) if fS is not None else 0.0
            aA = [abs(v) for v in ga]
            aS = [abs(v) for v in gs] if gs is not None else [0] * d
            arho = sum(aA[c] * cr[:, c] for c in range(d))
            srho = sum(aS[c] * cr[:, c] for c in range(d))
            Gc = [vA * aA[c] + vS * aS[c] for c in range(d)]
            G.append(Gc)
            GR.append(sum(Gc[c] * cr[:, c][None, :] for c in range(d)))
            wAA = absv(fAA)
            wAS = absv(fAS) if fAS is not None else 0.0
            wSS = absv(fSS) if fSS is not None else 0.0
            HR.append([wAA * aA[c] * arho[None, :] + wAS * (aA[c] * srho[None, :] + aS[c] * arho[None, :]) + wSS * aS[c] * srho[None, :] for c in range(d)])
        nf = len(facs)
        w1 = 0.0
        for c in range(d):
            gc = np.maximum(np.abs(g[c][0]), np.abs(g[c][1]))
            w1 = w1 + gc * cr[:, c][None, :]
        R2, R3 = remainder
        w1 = up((w1 + 0.5 * R2) * (1 + 16 * U))
        val = (dn(val[0] - w1), up(val[1] + w1))
        ng = []
        for c in range(d):
            hb = 0.0
            for f in range(nf):
                if dom == "tetra" and f > c:
                    continue
                other = 1.0
                for e in range(nf):
                    if e != f:
                        other = other * F[e]
                hb = hb + other * HR[f][c]
                for e in range(nf):
                    if e == f:
                        continue
                    rest = 1.0
                    for k in range(nf):
                        if k != f and k != e:
                            rest = rest * F[k]
                    hb = hb + rest * G[f][c] * GR[e]
            w2 = up((hb + 0.5 * R3[c]) * (1 + 32 * U))
            ng.append((dn(g[c][0] - w2), up(g[c][1] + w2)))
        g = ng
    return val, (g if want_grad else [])


def pkd_float(dom, n, idx, X, add_to=None):
    """PKD basis at X, optionally accumulated into a points-by-basis matrix."""
    X = np.asarray(X, dtype=float)

    def hj(alpha, A, S, N):
        H = [np.ones_like(A)]
        if N >= 1:
            H.append(((alpha + 2) * A + alpha * S) / 2)
        for m in range(1, N):
            a1 = 2 * (m + 1) * (m + alpha + 1) * (2 * m + alpha)
            a2 = (2 * m + alpha + 1) * alpha * alpha
            a3 = (2 * m + alpha) * (2 * m + alpha + 1) * (2 * m + alpha + 2)
            a4 = 2 * (m + alpha) * m * (2 * m + alpha + 2)
            H.append(((a2 * S + a3 * A) * H[m] - a4 * S * S * H[m - 1]) / a1)
        return H

    one = np.ones(len(X))
    out = np.empty((len(X), len(idx))) if add_to is None else add_to
    if dom == "triangle":
        q = hj(0, 2 * X[:, 0] + X[:, 1] - 1, 1 - X[:, 1], n)
        cache = {}
        for k, a in enumerate(idx):
            if a[0] not in cache:
                cache[a[0]] = hj(2 * a[0] + 1, 2 * X[:, 1] - 1, one, n - a[0])
            value = q[a[0]] * cache[a[0]][a[1]]
            if add_to is None:
                out[:, k] = value
            else:
                out[:, k] += value
        return out
    q = hj(0, 2 * X[:, 0] + X[:, 1] + X[:, 2] - 1, 1 - X[:, 1] - X[:, 2], n)
    ch = {}
    cr = {}
    for k, a in enumerate(idx):
        if a[0] not in ch:
            ch[a[0]] = hj(2 * a[0] + 1, 2 * X[:, 1] + X[:, 2] - 1, 1 - X[:, 2], n - a[0])
        m = a[0] + a[1]
        if m not in cr:
            cr[m] = hj(2 * m + 2, 2 * X[:, 2] - 1, one, n - m)
        value = q[a[0]] * ch[a[0]][a[1]] * cr[m][a[2]]
        if add_to is None:
            out[:, k] = value
        else:
            out[:, k] += value
    return out


# ---------------------------------------------------------------- basis and exact integrals


def full_indices(d, n):
    return [a for a in product(range(n + 1), repeat=d) if sum(a) <= n]


def shifted_legendre_coeffs(k):
    """Integer coefficients of P_k(2x - 1) in powers of x."""
    return [(-1) ** (k + j) * math.comb(k, j) * math.comb(k + j, j) for j in range(k + 1)]


_int_cache = {}


def exact_integrals(dom, idx):
    """Exact integrals of the basis products over the reference domain (fractions)."""
    key = (dom, tuple(idx))
    if key not in _int_cache:
        _int_cache[key] = _exact_integrals(dom, idx)
    return _int_cache[key]


@lru_cache(maxsize=None)
def _legendre_terms(k):
    """(power, coefficient) pairs of the ordinary Legendre polynomial P_k."""
    return [(k - 2 * j, Fraction((-1) ** j * math.comb(k, j) * math.comb(2 * k - 2 * j, k), 2 ** k))
            for j in range(k // 2 + 1)]


def prism_legendre_integral(i, j, k):
    """Integral of P_i(x) P_j(y) P_k(z) over the prism (triangle (0,0),(1,0),(0,1)) x [-1,1] (fractions).
    The z factor integrates to 2 for k = 0 and to 0 otherwise; x^a y^b integrates to a! b! / (a + b + 2)! over the triangle."""
    if k:
        return Fraction(0)
    total = Fraction(0)
    for a, ca in _legendre_terms(i):
        for b, cb in _legendre_terms(j):
            total += ca * cb * Fraction(math.factorial(a) * math.factorial(b), math.factorial(a + b + 2))
    return 2 * total


def _exact_integrals(dom, idx):
    d = DIM[dom]
    if dom == "pyramid":
        return [pyramid.legendre_integral(*a) for a in idx]
    if dom == "prism":
        return [prism_legendre_integral(*a) for a in idx]
    if dom in LEGENDRE:
        return [Fraction(2 ** d) if sum(a) == 0 else Fraction(0) for a in idx]
    n = max(sum(a) for a in idx)
    big = math.factorial(n + d)
    # A monomial integrates to prod(j!) / (sum(j) + d)!. Fold j! into
    # each Legendre coefficient and contract one coordinate at a time.
    # A suffix depends on earlier exponents only through their sum. Sorting
    # exploits simplex symmetry and leaves the shortest sum on the outside.
    weights = [[c * math.factorial(j) for j, c in enumerate(shifted_legendre_coeffs(k))]
               for k in range(n + 1)]
    denominators = [big // math.factorial(t + d) for t in range(n + 1)]

    @lru_cache(maxsize=None)
    def contract(degrees, offset):
        if not degrees:
            return denominators[offset]
        rest = degrees[1:]
        return sum(w * contract(rest, offset + j) for j, w in enumerate(weights[degrees[0]]))

    result = [Fraction(contract(tuple(sorted(a)), 0), big) for a in idx]
    contract.cache_clear()
    return result


# ---------------------------------------------------------------- parametrisation of a rule


class Param:
    """Rule as a function of an unknown vector u.

    Every point p has a weight u[widx[p]]. Coordinate c of point p is the affine form
    const[p, c] + sum_t coef[p, c, t] * u[kidx[p, c, t]] (kidx = -1 for unused terms, coef = +-1).
    cons: extra linear equations sum_k c_k u[k] = 1 with integer c_k (barycentric sums of simplex orbits).
    bary: indices of u that are barycentric coordinates (all nodes are inside iff these are >= 0)."""

    def __init__(self, dom, mode, u0, widx, cidx, csgn, cconst, idx, cons=None, bary=None):
        self.cons = cons or []
        self.exact_pair_limit = None
        # box rules: the centre residual in double-word arithmetic (dw_centre_residual_box); dw_failed is set
        # if it was out of range, force_exact switches it off for the retry with exact sums
        self.dw_failed = False
        self.force_exact = False
        # set by refine() for krawczyk(): the midpoint Jacobian at the starting centre (only a preconditioner)
        # and the enclosure of F at the refined centre (u, mid, rad), so neither is computed twice
        self.j_pre = None
        self.centre_enc = None
        # low part of a double-word centre u0 + u_lo (simplex, exact residual), see refine_low()
        self.u_lo = None
        self.bary = bary
        self.dom = dom
        self.mode = mode
        self.u0 = np.array(u0, dtype=float)
        self.widx = np.array(widx, dtype=int)
        ci = np.array(cidx, dtype=int)
        self.kidx = ci[:, :, None].copy()
        self.coef = np.array(csgn, dtype=float)[:, :, None].copy()
        self.const = np.array(cconst, dtype=float)
        self.idx = idx

    def set_affine(self, p, c, terms, const):
        """Make coordinate c of point p the affine form const + sum coef * u[k] over terms [(k, coef)]."""
        T = max(self.kidx.shape[2], len(terms))
        if T > self.kidx.shape[2]:
            pad = T - self.kidx.shape[2]
            self.kidx = np.concatenate([self.kidx, -np.ones(self.kidx.shape[:2] + (pad,), dtype=int)], axis=2)
            self.coef = np.concatenate([self.coef, np.zeros(self.coef.shape[:2] + (pad,))], axis=2)
        self.kidx[p, c, :] = -1
        self.coef[p, c, :] = 0.0
        for t, (k, cf) in enumerate(terms):
            self.kidx[p, c, t] = k
            self.coef[p, c, t] = cf
        self.const[p, c] = const

    def points(self, u, ru):
        """Centres and radii of weights and coordinates for the box u +- ru (radii include rounding)."""
        w0 = u[self.widx]
        wr = ru[self.widx]
        valid = self.kidx >= 0
        k = np.where(valid, self.kidx, 0)
        terms = np.where(valid, self.coef * u[k], 0.0)
        nterm = valid.sum(axis=2)
        c0 = self.const + terms.sum(axis=2)
        cr = (np.where(valid, np.abs(self.coef) * ru[k], 0.0)).sum(axis=2)
        # a single term without constant is exact; otherwise add a bound for the rounding of the sum
        inexact = (nterm >= 2) | ((nterm == 1) & (self.const != 0))
        err = (nterm + 1) * 2 * U * (np.abs(self.const) + np.abs(terms).sum(axis=2))
        cr = np.where(inexact, up(cr + err), cr)
        cr = np.where(nterm > 0, up(cr * (1 + 4 * U)) * (cr > 0), 0.0)
        return w0, wr, c0, cr

    def bary_forms(self):
        """Barycentric coordinates of every point as affine forms: list over points of d+1 (dict, const)."""
        d = self.const.shape[1]
        out = []
        for p in range(self.const.shape[0]):
            forms = []
            tot = {}
            totc = 1.0
            for c in range(d):
                f = {}
                for t in range(self.kidx.shape[2]):
                    k = int(self.kidx[p, c, t])
                    if k >= 0:
                        f[k] = f.get(k, 0.0) + float(self.coef[p, c, t])
                        tot[k] = tot.get(k, 0.0) - float(self.coef[p, c, t])
                forms.append((f, float(self.const[p, c])))
                totc -= float(self.const[p, c])
            forms.insert(0, ({k: v for k, v in tot.items() if v != 0.0}, totc))
            out.append(forms)
        return out


def pyramid_faces(x, tol):
    """Horizontal coordinates c of a pyramid node with |1 - z - |x[c]|| <= tol (one: slanted face, two: edge).

    Empty for tol = 0, so only the proof with the nodes placed on the boundary uses it, and for a node on the
    axis, where the apex z = 1 is already a fixed coordinate."""
    if tol <= 0:
        return []
    top = 1 - Fraction(x[2])
    return [c for c in (0, 1) if x[c] != 0 and abs(top - abs(Fraction(x[c]))) <= tol]


def full_param(dom, n, X, W, Xq=None, zero_tol=0.0):
    """All weights and coordinates free, except coordinates that lie exactly on a boundary face.

    On the simplex a node with 1 - sum x = 0 (or |1 - sum x| <= zero_tol) keeps that exactly: its largest
    coordinate becomes 1 minus the others. On the pyramid a node within zero_tol of a slanted face gets
    z = 1 - |x| (or 1 - |y|), and on an edge also |y| = |x|."""
    d = DIM[dom]
    u0 = []
    widx = []
    cidx = []
    csgn = []
    cconst = []
    for p in range(len(W)):
        widx.append(len(u0))
        u0.append(W[p])
        ci = []
        cs = []
        cc = []
        for c in range(d):
            v = X[p][c]
            if dom == "prism":
                fixed = c == 2 and abs(v) == 1.0
            else:
                fixed = (dom in LEGENDRE and abs(v) == 1.0) or (dom not in LEGENDRE and v == 0.0)
            if fixed:
                ci.append(-1)
                cs.append(1.0)
                cc.append(v)
            else:
                ci.append(len(u0))
                cs.append(1.0)
                cc.append(0.0)
                u0.append(v)
        cidx.append(ci)
        csgn.append(cs)
        cconst.append(cc)
    par = Param(dom, "full", u0, widx, cidx, csgn, cconst, full_indices(d, n))
    if (dom not in LEGENDRE or dom == "pyramid") and dom != "prism" and Xq is not None:
        drop = []
        for p in range(len(W)):
            if dom == "pyramid":
                on = pyramid_faces(X[p], zero_tol)
                if on:
                    k = int(par.kidx[p, on[0], 0])
                    # |x| as const + coef * u[k]; k < 0 if x = +-1 is fixed (then z = 0)
                    sx = math.copysign(1.0, X[p][on[0]])
                    # new values: (coordinate, coef of |x|, const)
                    for c, cf, cst in [(2, -1.0, 1.0)] + [(c, math.copysign(1.0, X[p][c]), 0.0) for c in on[1:]]:
                        if par.kidx[p, c, 0] >= 0:
                            drop.append(int(par.kidx[p, c, 0]))
                        par.set_affine(p, c, [(k, cf * sx)] if k >= 0 else [], cst if k >= 0 else cst + cf)
                continue
            lam0 = 1 - sum(Xq[p])
            if lam0 == 0 or abs(lam0) <= zero_tol:
                cm = int(np.argmax(X[p]))
                if par.kidx[p, cm, 0] < 0:
                    continue
                drop.append(int(par.kidx[p, cm, 0]))
                terms = [(int(par.kidx[p, c, 0]), -1.0) for c in range(d) if c != cm and par.kidx[p, c, 0] >= 0]
                par.set_affine(p, cm, terms, 1.0)
        if drop:
            # remove the unknowns that became dependent and renumber
            keep = np.array([k for k in range(len(par.u0)) if k not in set(drop)])
            new = -np.ones(len(par.u0), dtype=int)
            new[keep] = np.arange(len(keep))
            par.u0 = par.u0[keep]
            par.widx = new[par.widx]
            par.kidx = np.where(par.kidx >= 0, new[np.maximum(par.kidx, 0)], -1)
    return par


def group_elements(d):
    """All signed permutations g of R^d as (perm, signs): (g x)[c] = signs[c] * x[perm[c]]."""
    return [(pm, sg) for pm in permutations(range(d)) for sg in product([1.0, -1.0], repeat=d)]


def apply_g(g, x):
    pm, sg = g
    return tuple(sg[c] * x[pm[c]] for c in range(len(x)))


def node_deviation(X, centres, tol):
    """Maximum over centres of the nearest stored node distance in the infinity norm.

    The symmetry tolerance only suggests a first-coordinate search window.
    The actual distances to the nearest excluded coordinates certify the
    minimum even if the endpoints of that window were rounded.
    """
    points = np.asarray(X)
    points = points[np.argsort(points[:, 0])]
    x = points[:, 0]
    left = np.searchsorted(x, centres[:, 0] - tol)
    right = np.searchsorted(x, centres[:, 0] + tol, side="right")
    dev = 0.0
    for c, lo, hi in zip(centres, left, right):
        best = float(np.min(np.max(np.abs(points[lo:hi] - c), axis=1))) if lo < hi else INF
        if best <= dev:
            continue
        # The first-coordinate difference is a lower bound for every
        # excluded point on its side. Fall back to the full scan if needed.
        if (lo == hi or (lo and abs(x[lo - 1] - c[0]) < best)
                or (hi < len(x) and abs(x[hi] - c[0]) < best)):
            best = float(np.min(np.max(np.abs(points - c), axis=1)))
        dev = max(dev, best)
    return dev


def equal_pyramid_param(n, X, W):
    """Use a single common weight; the constant moment fixes it exactly."""
    u0 = [W[0]]
    cidx = []
    for p in X:
        cidx.append(list(range(len(u0), len(u0) + 3)))
        u0.extend(p)
    return Param("pyramid", "equal-pyramid", u0, [0] * len(W), cidx,
                 np.ones_like(X), np.zeros_like(X), full_indices(3, n))


def sym_param(dom, n, X, W, tol=1e-9, zero_tol=0.0):
    """Symmetry-reduced parametrisation for box domains and the pyramid.

    The group G is the set of all signed permutations that map the stored rule onto itself.
    Returns (param, deviation, group size) or None if G is trivial; deviation bounds the distance of
    the stored nodes and weights from the symmetrised rule at u0. Pyramid nodes within zero_tol of a slanted
    face are kept on it (see full_param)."""
    d = DIM[dom]
    keyof = lambda x: tuple(int(round(v / tol)) for v in x)
    where = {}
    for p in range(len(W)):
        where.setdefault(keyof(X[p]), []).append(p)
    G = []
    for g in group_elements(d):
        if dom == "pyramid" and (g[0][2] != 2 or g[1][2] != 1):
            continue
        ok = True
        for p in range(len(W)):
            img = where.get(keyof(apply_g(g, X[p])))
            if not img or not any(abs(W[q] - W[p]) <= tol * max(1.0, abs(W[p])) for q in img):
                ok = False
                break
        if ok:
            G.append(g)
    if len(G) <= 1:
        return None
    # equations: one per orbit of Legendre indices whose stabiliser has no sign change
    idx = []
    seen = set()
    for a in full_indices(d, n):
        if a in seen:
            continue
        orb = {}
        good = True
        for pm, sg in G:
            b = [0] * d
            sign = 1.0
            for c in range(d):
                b[pm[c]] = a[c]
                sign *= sg[c] ** a[c]
            b = tuple(b)
            if b in orb and orb[b] != sign:
                good = False
            orb[b] = sign
        seen.update(orb)
        if good:
            idx.append(a)
    # unknowns: per node orbit a weight and the free coordinates of its representative
    u0 = []
    widx = []
    cidx = []
    csgn = []
    cconst = []
    dev = 0.0
    done = set()
    for p in range(len(W)):
        if p in done:
            continue
        rep = X[p]
        orbit = set()
        for g in G:
            q = where[keyof(apply_g(g, rep))]
            orbit.update(q)
        done.update(orbit)
        stab = [g for g in G if keyof(apply_g(g, rep)) == keyof(rep)]
        # union-find with signs for the relations y[c] = s * y[perm[c]] of the stabiliser
        parent = list(range(d))
        rel = [1.0] * d
        zero = [False] * d

        def find(c):
            if parent[c] == c:
                return c, 1.0
            r, s2 = find(parent[c])
            return r, s2 * rel[c]

        for pm, sg in stab:
            for c in range(d):
                ra, sa = find(c)
                rb, sb = find(pm[c])
                want = sg[c]
                if ra == rb:
                    if sa != want * sb:
                        zero[ra] = True
                else:
                    parent[ra] = rb
                    rel[ra] = want * sb * sa
                    zero[rb] = zero[rb] or zero[ra]
        roots = {}
        for c in range(d):
            r, sc = find(c)
            roots.setdefault(r, []).append((c, sc))
        wi = len(u0)
        u0.append(sum(W[q] for q in orbit) / len(orbit))
        dev = max(dev, max(abs(W[q] - u0[wi]) for q in orbit))
        sym = {}
        on = pyramid_faces(rep, zero_tol) if dom == "pyramid" else []
        bound = {find(c)[0] for c in on[1:]} - {find(c)[0] for c in on[:1]}
        if on:
            bound.add(find(2)[0])
        for r, mem in roots.items():
            if r in bound:
                continue      # a function of |rep[on[0]]|, set below
            vals = [sc * rep[c] for c, sc in mem]
            v = sum(vals) / len(vals)
            if zero[find(r)[0]]:
                kind = ("const", 0.0)
            elif all(abs(rep[c]) == 1.0 for c, sc in mem) and all(x == vals[0] for x in vals):
                kind = ("const", vals[0])
            else:
                kind = ("par", len(u0))
                u0.append(v)
            for c, sc in mem:
                sym[c] = (kind, sc)
        if on:
            (kind, val), sc = sym[on[0]]
            # |x| = sx * x for x = rep[on[0]], so z = 1 - sx * x, and on an edge y = sign(y) * sx * x
            sx = math.copysign(1.0, rep[on[0]])
            for c in on[1:]:
                if find(c)[0] in bound:
                    sym[c] = ((kind, val), math.copysign(1.0, rep[c]) * sx * sc)
            sym[2] = (("const", 1.0 - sx * sc * val), 1.0) if kind == "const" else (("top", val), -sx * sc)
        pts = {}
        for g in G:
            pm, sg = g
            pt = []
            for c in range(d):
                (kind, val), sc = sym[pm[c]]
                if kind == "const":
                    pt.append(("const", sg[c] * sc * val))
                elif kind == "top":      # 1 +- u[val]; the pyramid's symmetries leave z unchanged
                    pt.append(("par", val, sc, 1.0))
                else:
                    pt.append(("par", val, sg[c] * sc))
            pts[tuple(pt)] = True
        if len(pts) != len(orbit):
            return None
        for pt in pts:
            widx.append(wi)
            ci = []
            cs = []
            cc = []
            for e in pt:
                if e[0] == "const":
                    ci.append(-1)
                    cs.append(1.0)
                    cc.append(e[1] if e[1] != 0 else 0.0)
                else:
                    ci.append(e[1])
                    cs.append(e[2])
                    cc.append(e[3] if len(e) > 3 else 0.0)
            cidx.append(ci)
            csgn.append(cs)
            cconst.append(cc)
    par = Param(dom, "sym", u0, widx, cidx, csgn, cconst, idx)
    # distance of the stored nodes from the symmetrised points
    w0, wr, c0, cr = par.points(par.u0, np.zeros(len(u0)))
    dev = max(dev, node_deviation(X, c0, tol))
    return par, float(up(dev * (1 + 1e-6) + 1e-300)), len(G)


def count_invariants(G, d, n):
    """Exact dimension of the G-invariant polynomials of degree <= n on the d-simplex (Burnside).

    Polynomials of degree <= n in x correspond to homogeneous polynomials of degree n in the d+1
    barycentric coordinates; a permutation fixes a monomial iff the exponents are constant on its cycles."""
    tot = 0
    for sg in G:
        seen = [False] * (d + 1)
        lens = []
        for i in range(d + 1):
            if not seen[i]:
                j = i
                L = 0
                while not seen[j]:
                    seen[j] = True
                    j = sg[j]
                    L += 1
                lens.append(L)
        ways = [1] + [0] * n
        for L in lens:
            for m in range(L, n + 1):
                ways[m] += ways[m - L]
        tot += ways[n]
    assert tot % len(G) == 0
    return tot // len(G)


def bary(x):
    return (1.0 - sum(x),) + tuple(x)


def apply_s(sg, x):
    """Permutation of the barycentric coordinates: lambda'_i = lambda_sg(i)."""
    lam = bary(x)
    return tuple(lam[sg[c]] for c in range(1, len(lam)))


def legendre_float(t, n):
    P = [np.ones_like(t), t]
    for k in range(1, n):
        P.append(((2 * k + 1) * t * P[k] - k * P[k - 1]) / (k + 1))
    return P[:n + 1]


def choose_equations(G, d, n, dim, seed=1):
    """Legendre indices whose symmetrisations are linearly independent, by greedy Gram-Schmidt.

    Soundness does not depend on this numerical choice: the Krawczyk test succeeds only if the
    chosen equations have a nonsingular Jacobian, which implies that they are independent, and
    their number equals the exact dimension of the invariant space."""
    idx = full_indices(d, n)
    rng = np.random.default_rng(seed)
    npt = 3 * dim + 20
    lam = rng.dirichlet(np.ones(d + 1), size=npt)
    cols = np.zeros((npt, len(idx)))
    for sg in G:
        xs = lam[:, [sg[c] for c in range(1, d + 1)]]
        cols += pkd_float("triangle" if d == 2 else "tetra", n, idx, xs)
    norms = np.linalg.norm(cols, axis=0)
    # symmetrisations that vanish are only rounding noise; drop them before normalising
    dead = norms < 1e-9 * norms.max()
    norms[dead] = 1
    cols = cols / norms
    cols[:, dead] = 0
    chosen = []
    R = cols.copy()
    for _ in range(dim):
        nr = np.linalg.norm(R, axis=0)
        j = int(np.argmax(nr))
        if nr[j] < 1e-8:
            return choose_equations_pivoted(cols, idx, dim)
        chosen.append(j)
        qv = R[:, j] / nr[j]
        R = R - np.outer(qv, qv @ R)
        R[:, j] = 0
    return [idx[j] for j in sorted(chosen)]


def choose_equations_pivoted(cols, idx, dim):
    """Fallback of choose_equations for high degrees, where the greedy Gram-Schmidt above loses
    orthogonality and stops early: the same greedy choice (largest remaining column), but every
    remaining column is orthogonalised twice against all chosen directions. The threshold is
    relative to the largest column. As above, soundness does not depend on this choice."""
    chosen = []
    Q = np.zeros((cols.shape[0], 0))
    R = cols.copy()
    work = np.empty_like(R)
    first = None
    for _ in range(dim):
        nr = np.linalg.norm(R, axis=0)
        j = int(np.argmax(nr))
        if first is None:
            first = nr[j]
        if nr[j] < 1e-13 * first:
            return None
        chosen.append(j)
        qv = R[:, j] / nr[j]
        qv = qv - Q @ (Q.T @ qv)
        qv = qv / np.linalg.norm(qv)
        Q = np.column_stack([Q, qv])
        # Keep both projections in the same order, sharing their output buffer.
        np.outer(qv, qv @ R, out=work)
        R -= work
        np.matmul(Q, Q.T @ R, out=work)
        R -= work
        R[:, chosen] = 0
    return [idx[j] for j in sorted(chosen)]


def choose_equations_by_degree(G, d, n, seed=1):
    """Choose symmetrised PKD equations independently at each total degree.

    The polynomials of exact degree k that are orthogonal to all lower degrees form a space that every
    symmetry of the simplex maps onto itself, so the symmetrised PKD functions of degree k span the
    invariants of that block. Exact invariant counts give each block's rank. The floating-point choice only
    proposes indices for the rigorous test (its soundness does not depend on the choice), and each block is
    small (at most n + 1 functions on the triangle, (n + 1)(n + 2) / 2 on the tetrahedron), whereas one greedy
    choice over all functions costs (equations)^2 x (functions) x (sample points)."""
    dom = "triangle" if d == 2 else "tetra"
    idx = full_indices(d, n)
    degrees = np.array([sum(a) for a in idx])
    ranks = []
    previous_dim = 0
    for degree in range(n + 1):
        dim = count_invariants(G, d, degree)
        ranks.append(dim - previous_dim)
        previous_dim = dim
    rng = np.random.default_rng(seed)
    lam = rng.dirichlet(np.full(d + 1, 0.5), size=3 * max(ranks) + 20)
    # Generate one contiguous basis column at a time, adding permutations in order.
    cols = np.zeros((len(lam), len(idx)), order="F")
    for sg in G:
        pkd_float(dom, n, idx, lam[:, [sg[c] for c in range(1, d + 1)]], add_to=cols)
    selected = []
    for degree in range(n + 1):
        rank = ranks[degree]
        if rank == 0:
            continue
        block_indices = np.flatnonzero(degrees == degree)
        block = cols[:, block_indices]
        norms = np.linalg.norm(block, axis=0)
        dead = norms < 1e-9 * norms.max()
        block[:, dead] = 0
        norms[dead] = 1
        chosen = choose_equations_pivoted(block / norms, [idx[j] for j in block_indices], rank)
        if chosen is None:
            return None
        selected.extend(chosen)
    return sorted(selected)


def simplex_sym_param(dom, n, X, W, Xq, tol=1e-9, zero_tol=0.0):
    """Retry hash-based orbit proposals at smaller scales if close distinct nodes alias.

    This is only a numerical proposal; the exact invariant count, barycentric
    constraints, full stored-number check and Krawczyk test remain unchanged.
    """
    for scale in (1, .1, .01, .001):
        par = _simplex_sym_param(dom, n, X, W, Xq, tol * scale, zero_tol)
        if par is not None:
            return par
    return None


def _simplex_sym_param(dom, n, X, W, Xq, tol, zero_tol):
    """Symmetry-reduced parametrisation for the simplex: G = permutations of the barycentric
    coordinates that map the stored rule onto itself. Unknowns per orbit: a weight and one barycentric
    value per class of the stabiliser; a linear equation per orbit keeps the barycentric sum at 1."""
    d = DIM[dom]
    keyof = lambda x: tuple(int(round(v / tol)) for v in x)
    where = {}
    for p in range(len(W)):
        where.setdefault(keyof(X[p]), []).append(p)
    # One stored point per key is necessary for bijective orbit matching.
    if any(len(indices) != 1 for indices in where.values()):
        return None
    G = []
    for sg in permutations(range(d + 1)):
        ok = True
        for p in range(len(W)):
            img = where.get(keyof(apply_s(sg, X[p])))
            if not img or not any(abs(W[q] - W[p]) <= tol * max(1.0, abs(W[p])) for q in img):
                ok = False
                break
        if ok:
            G.append(sg)
    if len(G) <= 1:
        return None
    # Hash proposals need not be a group: require exact closure of the
    # candidate permutations before counting invariant equations.
    group = set(G)
    if any(tuple(g[h[i]] for i in range(d + 1)) not in group for g in G for h in G):
        return None
    dim = count_invariants(G, d, n)
    idx = choose_equations_by_degree(G, d, n)
    if idx is None:
        idx = choose_equations(G, d, n, dim)
    if idx is None:
        return None
    u0 = []
    widx = []
    cidx = []
    csgn = []
    cconst = []
    cons = []
    bvars = []
    dev = 0.0
    done = set()
    for p in range(len(W)):
        if p in done:
            continue
        rep = X[p]
        lam = bary(rep)
        lamq = [1 - sum(Xq[p])] + list(Xq[p])
        orbit = set()
        for sg in G:
            orbit.update(where[keyof(apply_s(sg, rep))])
        if done.intersection(orbit):
            return None
        done.update(orbit)
        stab = [sg for sg in G if keyof(apply_s(sg, rep)) == keyof(rep)]
        parent = list(range(d + 1))

        def find(i):
            while parent[i] != i:
                i = parent[i]
            return i

        for sg in stab:
            for i in range(d + 1):
                a = find(i)
                b = find(sg[i])
                if a != b:
                    parent[a] = b
        classes = {}
        for i in range(d + 1):
            classes.setdefault(find(i), []).append(i)
        wi = len(u0)
        u0.append(sum(W[q] for q in orbit) / len(orbit))
        dev = max(dev, max(abs(W[q] - u0[wi]) for q in orbit))
        of = {}
        row = []
        for r, mem in classes.items():
            if all(abs(lamq[i]) <= zero_tol for i in mem):
                of[r] = None
            else:
                k = len(u0)
                u0.append(sum(lam[i] for i in mem) / len(mem))
                of[r] = k
                bvars.append(k)
                row.append((k, len(mem)))
        cons.append(row)
        pts = {}
        reverse = {}
        for sg in G:
            pt = tuple(of[find(sg[c])] for c in range(1, d + 1))
            match = where[keyof(apply_s(sg, rep))][0]
            # Exact parameter tuples must correspond bijectively to stored
            # nodes, including when stabilizers identify several permutations.
            if (pt in pts and pts[pt] != match) or (match in reverse and reverse[match] != pt):
                return None
            pts[pt] = match
            reverse[match] = pt
        if len(pts) != len(orbit):
            return None
        for pt, match in pts.items():
            dev = max(dev, max(abs(X[match][c] - (u0[k] if k is not None else 0.0))
                               for c, k in enumerate(pt)))
            widx.append(wi)
            cidx.append([-1 if k is None else k for k in pt])
            csgn.append([1.0] * d)
            cconst.append([0.0] * d)
    par = Param(dom, "sym", u0, widx, cidx, csgn, cconst, idx, cons=cons, bary=bvars)
    w0, wr, c0, cr = par.points(par.u0, np.zeros(len(u0)))
    dev = max(dev, node_deviation(X, c0, tol))
    return par, float(up(dev * (1 + 1e-6) + 1e-300)), len(G)


def float_residual(par, n, u):
    """Moment residual in floating point (only used to improve the centre, not for any proof)."""
    if getattr(par, "pyramid_basis", False):
        return centre_residual(par, n, u, pyramid_basis_integrals(par.idx))[0]
    w0, wr, c0, cr = par.points(u, np.zeros(len(u)))
    d = DIM[par.dom]
    if par.dom in LEGENDRE:
        A = np.array(par.idx, dtype=int)
        tabs = [np.array(legendre_float(c0[:, c], n)) for c in range(d)]
        B = np.ones((len(A), len(w0)))
        for c in range(d):
            B = B * tabs[c][A[:, c]]
        ex = np.array([float(2 ** d) if sum(a) == 0 else 0.0 for a in par.idx])
        if par.dom in ("pyramid", "prism"):
            ex = np.array(exact_integrals(par.dom, par.idx), dtype=float)
        F = B @ w0 - ex
    else:
        B = pkd_float(par.dom, n, par.idx, c0)
        ex = np.array([float(VOL[par.dom]) if sum(a) == 0 else 0.0 for a in par.idx])
        F = w0 @ B - ex
    if par.cons:
        F = np.concatenate([F, [sum(c * u[k] for k, c in row) - 1.0 for row in par.cons]])
    return F


# Keep the rank-one update workspace at about 512 KiB, even when the
# null space has thousands of columns. One complete row is the minimum.
OUTER_TILE_ENTRIES = 65_536


def _outer_workspace(A):
    rows = max(1, min(len(A), OUTER_TILE_ENTRIES // max(1, A.shape[1])))
    return np.empty((rows, A.shape[1]), dtype=A.dtype)


def _subtract_outer(A, x, y, work):
    """A -= outer(x, y), using a reusable tile. The dot product that
    produced y is complete before modifying any row of A."""
    for start in range(0, len(A), len(work)):
        block = A[start:start + len(work)]
        values = work[:len(block)]
        np.multiply(x[start:start + len(block), None], y, out=values)
        block -= values


def householder_apply(h, tau, E):
    """Q E for the QR factorisation in the raw form of numpy (h, tau): Q = H_0 H_1 ... H_{K-1},
    H_i = I - tau_i v_i v_i^T, v_i = (0, ..., 0, 1, h[i, i+1:]). E is changed in place and returned.

    Q itself (a square matrix of the size of the long side) is never formed."""
    if E.ndim == 2:
        work = _outer_workspace(E)
    for i in range(len(tau) - 1, -1, -1):
        v = h[i, i:].copy()
        v[0] = 1.0
        if E.ndim == 1:
            E[i:] -= (tau[i] * (v @ E[i:])) * v
        else:
            _subtract_outer(E[i:], tau[i] * v, v @ E[i:], work)
    return E


def min_norm_solver(J):
    """Function f -> minimum-norm solution of J x = f (floating point, not part of the proof).

    One QR factorisation of J^T (kept as Householder reflectors) serves all right-hand sides of the chord
    iteration: x = Q (R^-T f, 0). If J has more rows than columns or is numerically rank deficient, the
    singular value decomposition of lstsq is used instead."""
    M, q = J.shape
    if M <= q:
        h, tau = np.linalg.qr(J.T, mode="raw")
        Rt = np.tril(h[:, :M])
        dg = np.abs(np.diag(Rt))
        if dg.size > 0 and dg.min() > 1e-12 * dg.max():
            def solve(f):
                x = np.zeros(q)
                x[:M] = np.linalg.solve(Rt, f)
                return householder_apply(h, tau, x)
            return solve
        del h, tau, Rt
    return lambda f: np.linalg.lstsq(J, f, rcond=None)[0]


# refine(): the Jacobian at the starting centre is reused as the preconditioner of krawczyk() only if the centre
# moved by at most this much (a worse preconditioner is still rigorous, but the test may fail).
PRECOND_SHIFT = 1e-12


def refine(par, n, exact, steps=4):
    """Chord-Newton steps (minimum norm) on the centre (not part of the proof); returns the shift.

    The residual is the exact one where it is available, otherwise floating point. With a floating-point residual
    the centre can only be improved down to the rounding noise of the residual times the norm of the inverse
    Jacobian; for an ill-conditioned rule that leaves a Newton step which is too large for the Krawczyk test.
    With the exact residual the centre converges to the nearest floats.

    Keeps the Jacobian (par.j_pre) and any residual enclosure at the final
    centre (par.centre_enc) for krawczyk(), which would otherwise compute both again."""
    u = par.u0.copy()
    use_exact = dw_applies(par) or exact_centre_applies(par)
    zero = np.zeros(len(u))
    products = None
    if par.dom == "tetra" and par.mode == "sym" and not use_exact:
        # The initial Jacobian already encloses every basis value needed by
        # residual(). Use its usual two product arrays here, before the QR.
        shape = len(par.idx), len(par.const)
        products = np.empty(shape), np.empty(shape)
    Jm, _ = jacobian(par, n, u, zero, midpoint_only=True, products=products)
    initial = None
    if products is not None:
        initial = _residual_from_products(par, u, zero, exact, *products)
        del products
    solve = min_norm_solver(Jm)
    par.j_pre = Jm
    del Jm

    def resid(v):
        if use_exact:
            return centre_residual(par, n, v, exact)
        return float_residual(par, n, v), None

    fm, fr = resid(u)
    best = float(np.max(np.abs(fm)))
    for _ in range(steps):
        un = u - solve(fm)
        if np.array_equal(un, u):
            # the step is below the float resolution of every unknown: converged, no residual needed
            break
        fn, frn = resid(un)
        val = float(np.max(np.abs(fn)))
        if not np.isfinite(val) or val >= best:
            break
        u = un
        fm = fn
        fr = frn
        best = val
    shift = float(up(np.max(np.abs(u - par.u0)) * (1 + 1e-6) + 1e-300))
    if shift > PRECOND_SHIFT:
        # the centre moved too far for the old Jacobian to be a good preconditioner (e.g. square 113/2244 moves
        # by 8e-9): krawczyk() computes it again at the new centre
        par.j_pre = None
    # The iteration still uses float_residual. A change to any unknown,
    # even just a weight, invalidates the initial interval enclosure.
    if initial is not None and np.array_equal(u, par.u0):
        fm, fr = initial
    par.u0 = u
    par.centre_enc = (u.copy(), fm, fr) if fr is not None else None
    return shift


def refine_low(par, n, steps=3):
    """Double-word centre on the triangle and tetrahedron: chord-Newton steps on a low part u_lo, with the exact
    residual at u0 + u_lo (a dyadic rational). Not part of the proof.

    refine() can only bring the centre to the nearest floats; the exact residual there is about 1e-16, and the
    Newton step C F that sets the smallest Krawczyk box is that times the norm of the inverse Jacobian. Rules
    with nodes close to an edge have large second derivatives, and the box that the step requires is then too
    wide for the contraction (max |K|/r of 1e14 and more). With u0 + u_lo the residual drops to about 1e-30,
    and the box can be tiny. krawczyk() encloses the Jacobian around the exact centre u0 + u_lo with radius r
    (jacobian(dw_centre=True)): over u0 +- (|u_lo| + r) its width |C| |J''| |u_lo| alone exceeds 1 at degree 115
    and above (max |K|/r ~ 500 with |u_lo| ~ 5e-17)."""
    u = par.u0
    Jm, _ = jacobian(par, n, u, np.zeros(len(u)), midpoint_only=True)
    solve = min_norm_solver(Jm)
    par.j_pre = Jm
    del Jm
    lo = np.zeros(len(u))
    fm, fr = exact_centre_residual_simplex(par, n, u, lo)
    best = float(np.max(np.abs(fm)))
    for _ in range(steps):
        ln = lo - solve(fm)
        fn, frn = exact_centre_residual_simplex(par, n, u, ln)
        val = float(np.max(np.abs(fn)))
        if not np.isfinite(val) or val >= best:
            break
        lo = ln
        fm = fn
        fr = frn
        best = val
    # Renormalise: the low part can be as large as the Newton step (1e-12), and the Jacobian enclosure over
    # u0 +- |u_lo| would then be too wide. hi = fl(u0 + u_lo) and lo = u0 + u_lo - hi exactly (two_sum), so the
    # centre is the same dyadic rational and |lo| is below one unit in the last place of hi.
    hi, lo = two_sum(u, lo)
    moved = float(up(np.max(np.abs(hi - u)) * (1 + 1e-6) + 1e-300))
    if moved > PRECOND_SHIFT:
        par.j_pre = None
    par.u0 = hi
    par.u_lo = lo
    par.centre_enc = (hi.copy(), fm, fr)
    return moved


def refine_low_box(par, n, exact, steps=4):
    """Double-word centre u0 + u_lo on a box domain (square, cube): chord-Newton steps on a low part u_lo with the
    exact residual at u0 + u_lo. Not part of the proof; the same as refine_low for the simplex.

    refine() only brings the centre to the nearest floats, where the exact residual is about 1e-16. For a rule with
    an orbit almost on an axis (an orbit (a, b) with b = 1e-8 almost coincides with the orbit (a, 0)) the Jacobian
    column of b is proportional to b, the Newton step C F that fixes the smallest Krawczyk box is then much larger
    than b, and no box passes the test. With the residual at u0 + u_lo at about 1e-30 the box can have a radius far
    below b. The Jacobian is enclosed over u0 +- (|u_lo| + r) as before; |u_lo| is at most one unit in the last
    place of u0 (two_sum), so that costs nothing."""
    u = par.u0
    Jm, _ = jacobian(par, n, u, np.zeros(len(u)), midpoint_only=True)
    solve = min_norm_solver(Jm)
    par.j_pre = Jm
    del Jm
    lo = np.zeros(len(u))
    fm, fr = exact_centre_residual(par, n, u, exact, lo)
    best = float(np.max(np.abs(fm)))
    for _ in range(steps):
        ln = lo - solve(fm)
        fn, frn = exact_centre_residual(par, n, u, exact, ln)
        val = float(np.max(np.abs(fn)))
        if not np.isfinite(val) or val >= best:
            break
        lo = ln
        fm = fn
        fr = frn
        best = val
    hi, lo = two_sum(u, lo)
    moved = float(up(np.max(np.abs(hi - u)) * (1 + 1e-6) + 1e-300))
    if moved > PRECOND_SHIFT:
        par.j_pre = None
    par.u0 = hi
    par.u_lo = lo
    par.centre_enc = (hi.copy(), fm, fr)
    return moved


# ---------------------------------------------------------------- residual and Jacobian enclosures


def basis_tables(par, n, c0, cr):
    """Per coordinate the enclosures of P_k and dP_k/dx at all points."""
    d = DIM[par.dom]
    return [coord_tables(par.dom, n, c0[:, c], cr[:, c]) for c in range(d)]


def basis_enclosure(par, n, c0, cr, want_grad):
    """Legendre products on boxes (and for the stored-number check), the PKD basis on simplices.

    The enclosure of every point (column) depends only on that point, so the points are processed in
    blocks of POINT_BLOCK and the columns are joined afterwards. The results are identical; only the
    temporary arrays, which are many times larger than the result, exist for one block at a time."""
    npts = c0.shape[0]
    if npts <= POINT_BLOCK:
        return basis_enclosure_block(par, n, c0, cr, want_grad)
    vlo = []
    vhi = []
    glo = None
    ghi = None
    for s in range(0, npts, POINT_BLOCK):
        (blo, bhi), bg = basis_enclosure_block(par, n, c0[s:s + POINT_BLOCK], cr[s:s + POINT_BLOCK], want_grad)
        vlo.append(blo)
        vhi.append(bhi)
        if glo is None:
            glo = [[] for _ in bg]
            ghi = [[] for _ in bg]
        for c, (a, b) in enumerate(bg):
            glo[c].append(a)
            ghi[c].append(b)
        del blo, bhi, bg
    val = (np.concatenate(vlo, axis=1), np.concatenate(vhi, axis=1))
    grads = [(np.concatenate(glo[c], axis=1), np.concatenate(ghi[c], axis=1)) for c in range(len(glo))]
    return val, grads


def _init_tetra_worker(idx, cache):
    # Each worker handles entire blocks. Disable the inner factor-table pool.
    from types import SimpleNamespace
    global JOBS, _tetra_basis
    JOBS = 1
    _tetra_basis = SimpleNamespace(dom="tetra", idx=idx, cache=cache)
    _tab_cache.clear()


def _tetra_block(start, n, c0, cr, want_grad, cq, crb):
    return pkd_enclosure(_tetra_basis, n, c0, cr, want_grad, cq, crb, cache=_tetra_basis.cache, start=start)


def enclosure_blocks(par, n, c0, cr, want_grad, cq=None, crb=None):
    """Yield point blocks in their original order, including for parallel proofs."""
    npts = len(c0)
    starts = range(0, npts, POINT_BLOCK)
    cache = getattr(par, "tetra_centre", None)
    if cache is not None:
        # Never use rounded coordinates in place of exact double-word ones.
        if (cq is not None or n != cache.n or tuple(par.idx) != cache.idx
                or c0.dtype != np.float64 or c0.shape != (npts, 3)
                or not cache.points or cache.block_size != POINT_BLOCK):
            cache = None
        else:
            cache.prepare(c0)

    def args(s):
        block = slice(s, s + POINT_BLOCK)
        return (n, c0[block], cr[block], want_grad,
                None if cq is None else cq[block], None if crb is None else crb[block])

    # The Taylor arrays are large. Budget roughly 2 GiB across workers for
    # temporaries. Reserve 1 KiB per pair for tables, results and transfers,
    # plus 512 bytes per pair in the active Taylor tile and fixed overhead.
    # Small systems and single blocks retain the existing evaluation path.
    workers = 1
    if par.dom == "tetra" and par.mode != "stored" and JOBS > 1 and len(starts) > 1:
        pairs = len(par.idx) * POINT_BLOCK
        if pairs >= 8192:
            per_worker = (64 << 20) + 1024 * pairs + 512 * min(pairs, PKD_TILE_PAIRS)
            workers = min(JOBS, len(starts), (2 << 30) // per_worker)
    if workers < 2:
        for s in starts:
            if cache is None:
                result = basis_enclosure_block(par, *args(s))
            else:
                result = pkd_enclosure(par, *args(s), cache=cache, start=s)
            yield s, min(s + POINT_BLOCK, npts), result
            del result
        if cache is not None:
            cache.ready = True
        return

    import concurrent.futures
    from collections import deque
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_init_tetra_worker,
                                               initargs=(par.idx, cache)) as pool:
        # Keep at most one future per worker. Eager map would retain large
        # gradient arrays for every completed block behind a slow one.
        pending = deque()
        for s in starts:
            pending.append((s, pool.submit(_tetra_block, s, *args(s))))
            if len(pending) == workers:
                start, future = pending.popleft()
                yield start, min(start + POINT_BLOCK, npts), future.result()
        for start, future in pending:
            yield start, min(start + POINT_BLOCK, npts), future.result()
    # Publish only after all disjoint blocks have completed successfully.
    if cache is not None:
        cache.ready = True


# ---------------------------------------------------------------- orthogonal pyramid existence fallback

# For x=(1-z)u, y=(1-z)v the volume element is (1-z)^2 du dv dz.
# The polynomial phi_ijk = H_i^0(x,1-z) H_j^0(y,1-z)
#                       * P_k^(2i+2j+2,0)(2z-1),
# H_m^a(A,S)=S^m P_m^(a,0)(A/S), is defined even on the apex by its
# homogeneous recurrence. Legendre orthogonality in u,v leaves Jacobi
# orthogonality in z with weight (1-z)^(2i+2j+2). These nonzero orthogonal
# polynomials of total degree <= n number dim P_n and therefore span it.
# Under x/y sign changes and interchange they transform exactly as the
# Legendre products, so the existing pyramid symmetry reduction applies.

def pyramid_basis_integrals(idx):
    return [Fraction(4, 3) if sum(a) == 0 else Fraction(0) for a in idx]


@lru_cache(maxsize=8192)
def _pyramid_factor_centre(alpha, a, s, n):
    return homog_jacobi_int(alpha, a, s, n, order=2, s_partials=True)


def _pyramid_factor_table(c0, cr, alpha, ga, gs, ac, sc, n):
    """Value and first partials in A,S of a homogeneous Jacobi factor.

    A=ac+ga*x, S=sc+gs*x are exact dyadic linear forms at the float centre.
    The integer recurrence gives correctly rounded centre value, first and
    second derivatives. Over a box use first-order Taylor with a rigorous
    quadratic remainder, bounding second (or third) derivatives by the
    existing outward interval recurrence on the entire box.
    """
    centres = []
    for row in c0:
        q = tuple(Fraction(float(v)) for v in row)
        a = ac + sum(v*w for v,w in zip(ga, q))
        s = sc + sum(v*w for v,w in zip(gs, q))
        centres.append(_pyramid_factor_centre(alpha, a, s, n))
    values = np.asarray(centres).transpose(1, 2, 0)
    tab = [(dn(v), up(v)) for v in values]
    if np.any(cr):
        A = iv_lin(c0, cr, ga, ac)
        S = iv_lin(c0, cr, gs, sc)
        H = homog_jacobi_box(alpha, A, S, n, s_partials=True)
        # Three nonnegative terms; 8U covers the products and sum. All
        # coefficients are 0, +/-1 or 2, so the products are exact (absent
        # overflow). One outward step also covers underflow.
        ar = up(np.sum(np.abs(ga)[None, :] * cr, axis=1) * (1 + 8*U))
        sr = up(np.sum(np.abs(gs)[None, :] * cr, axis=1) * (1 + 8*U))

        def bound(p, q):
            return np.array([absb(t) for t in H[(p, q)]])

        # Table order H, H_A, H_S, H_AA, H_AS, H_SS. Keep the centre
        # enclosures separate from expanded results.
        result = []
        for i, (p, q, j, k) in enumerate(((0,0,1,2), (1,0,3,4), (0,1,4,5))):
            lin = up(up(absb(tab[j])*ar) + up(absb(tab[k])*sr))
            rem = up(up(bound(p+2,q)*up(ar*ar)) + up(2*up(bound(p+1,q+1)*up(ar*sr))))
            rem = up(rem + up(bound(p,q+2)*up(sr*sr)))
            rad = up(lin + up(rem*.5))
            lo, hi = tab[i]
            result.append((dn(lo-rad), up(hi+rad)))
        return result
    return tab[:3]


def pyramid_basis_enclosure(par, n, c0, cr, want_grad):
    """Outward interval products and chain-rule gradients of phi_ijk."""
    i, j, k = np.asarray(par.idx).T
    x = _pyramid_factor_table(c0, cr, 0, (1,0,0), (0,0,-1), 0, 1, n)
    y = _pyramid_factor_table(c0, cr, 0, (0,1,0), (0,0,-1), 0, 1, n)
    R = [np.empty((len(i), len(c0))) for _ in range(4)]
    for m in set(i+j):
        inds = np.where(i+j == m)[0]
        rr = _pyramid_factor_table(c0, cr, 2*int(m)+2, (0,0,2), (0,0,0), -1, 1, n-int(m))
        for table, t in zip(R, (*rr[0], *rr[1])):
            table[inds] = t[k[inds]]
    p, q, r = iv_take(x[0], i), iv_take(y[0], j), tuple(R[:2])
    pq = iv_m(p, q)
    value = iv_m(pq, r)
    if not want_grad:
        return value, []
    gx = iv_m(iv_m(iv_take(x[1], i), q), r)
    gy = iv_m(iv_m(p, iv_take(y[1], j)), r)
    # z affects S=1-z in each horizontal factor and A=2z-1 in the final factor.
    gz = iv_sub(iv_m(pq, iv_2(tuple(R[2:]))),
                iv_add(iv_m(iv_m(iv_take(x[2], i), q), r),
                       iv_m(iv_m(p, iv_take(y[2], j)), r)))
    return value, [gx, gy, gz]


def basis_enclosure_block(par, n, c0, cr, want_grad, cq=None, crb=None):
    """Basis enclosure for one block of points (cq, crb: exact centres, see pkd_enclosure; simplex only)."""
    if getattr(par, "pyramid_basis", False):
        assert cq is None and crb is None
        return pyramid_basis_enclosure(par, n, c0, cr, want_grad)
    if par.dom not in LEGENDRE and par.mode != "stored":
        return pkd_enclosure(par, n, c0, cr, want_grad, cq, crb)
    return phi_enclosure(par, basis_tables(par, n, c0, cr), want_grad)


def phi_enclosure(par, tabs, want_grad):
    """Enclosures of the basis products (rows) at all points (columns), and of their gradients."""
    d = DIM[par.dom]
    A = np.array(par.idx, dtype=int)
    flo = np.ones((len(A), tabs[0][0].shape[1]))
    fhi = np.ones_like(flo)
    for c in range(d):
        flo, fhi = iv_mul(flo, fhi, tabs[c][0][A[:, c]], tabs[c][1][A[:, c]])
    grads = []
    if want_grad:
        for c in range(d):
            glo = np.ones_like(flo)
            ghi = np.ones_like(flo)
            for e in range(d):
                if e == c:
                    glo, ghi = iv_mul(glo, ghi, tabs[e][2][A[:, e]], tabs[e][3][A[:, e]])
                else:
                    glo, ghi = iv_mul(glo, ghi, tabs[e][0][A[:, e]], tabs[e][1][A[:, e]])
            grads.append((glo, ghi))
    return (flo, fhi), grads


def stored_residual(par, n, u, ru, exact):
    """Enclosure (mid, rad) of F for the stored numbers (Legendre products, all basis functions up to degree n),
    with the sums over the nodes as float matrix products.

    The values phi_a(x_p) are enclosed by midpoint and radius from the rigorous per-coordinate enclosures of
    coord_tables(); the weighted sums use matrix-vector products, whose rounding error is at most
    gamma(k) |B| |w| for k terms in any order of summation (blocked or multithreaded BLAS included). The radius
    is therefore about 1e-13 (relative to sum |w phi|) instead of about 1e-16 with exact summation, which is far
    below the tolerance RES_TOL of the stored numbers. Same quantity as residual(), only the sums differ."""
    d = DIM[par.dom]
    w0, wr, c0, cr = par.points(u, ru)
    npts = c0.shape[0]
    tabs = basis_tables(par, n, c0, cr)
    # Per coordinate, store the midpoint and its absolute value plus the radius.
    tm = []
    magnitude = []
    for c in range(d):
        m, r = to_midrad(tabs[c][0], tabs[c][1])
        tm.append(m)
        magnitude.append(np.abs(m) + r)
    A = np.array(par.idx, dtype=int)
    M = len(A)
    fm = np.empty(M)
    fr = np.empty(M)
    rows = max(1, int(4_000_000 // max(1, npts)))
    # The sums over the nodes in nb blocks of bs nodes (bs ~ sqrt(points)): each block sum and then the sum of the
    # block sums is a sum of at most bs resp. nb terms in some order, so the rounding error is at most
    # (gamma(bs) + gamma(nb) (1 + gamma(bs))) sum |B w| instead of gamma(points) sum |B w|.
    bs = max(1, int(math.ceil(math.sqrt(npts))))
    nb = -(-npts // bs)
    pad = nb * bs - npts
    w0 = np.concatenate([w0, np.zeros(pad)])
    wr = np.concatenate([wr, np.zeros(pad)])
    wa = np.abs(w0)
    gk = gamma(bs + 2) + gamma(nb + 2) * (1 + gamma(bs + 2))
    gs = gamma(npts + 2)

    def blocked(B, v):
        Bp = np.concatenate([B, np.zeros((B.shape[0], pad))], axis=1) if pad else B
        return np.einsum("rnb,nb->rn", Bp.reshape(B.shape[0], nb, bs), v.reshape(nb, bs)).sum(axis=1)

    for b0 in range(0, M, rows):
        Ab = A[b0:b0 + rows]
        # Keep the original BLAS and summation shapes. Build the products
        # in smaller tiles so their temporary arrays fit in cache.
        Bm = np.empty((len(Ab), npts))
        Br = np.empty_like(Bm)
        tile = max(1, STORED_TILE_PAIRS // max(1, npts))
        for start in range(0, len(Ab), tile):
            end = min(start + tile, len(Ab))
            part = Ab[start:end]
            mid = Bm[start:end]
            mid[:] = tm[0][part[:, 0]]
            mag = magnitude[0][part[:, 0]]
            for c in range(1, d):
                mid *= tm[c][part[:, c]]
                mag *= magnitude[c][part[:, c]]
            # |phi - mid| <= (prod (|m_c| + r_c) - prod |m_c|) + gamma(d) prod |m_c|, and prod |m_c| >= |mid| (1 - gamma(d));
            # so |phi - mid| <= mag - |mid| (1 - gamma(d))^2 <= mag - |mid| (1 - 3 gamma(d + 2)), where mag is the product
            # of (|m_c| + r_c) computed in floats and rounded up by the factor 1 + gamma(d + 2) and one step
            mag = up(mag * (1 + gamma(d + 2)))
            Br[start:end] = up(mag - dn(np.abs(mid) * (1 - 3 * gamma(d + 2))))
        s = blocked(Bm, w0)
        # rounding of the products Bm w0 and their sums, radii of the values and of the weights; the sums of
        # nonnegative terms below are themselves rounded by at most the factor 1 + gamma(points + 2)
        np.abs(Bm, out=Bm)
        absum = Bm @ wa[:npts]
        rad = gk * absum + Br @ (wa[:npts] + wr[:npts]) + Bm @ wr[:npts]
        fm[b0:b0 + len(Ab)] = s
        fr[b0:b0 + len(Ab)] = up(rad * (1 + 2 * gs) + M * TINY)
    elo = np.array([frac_lo(q) for q in exact])
    ehi = np.array([frac_hi(q) for q in exact])
    em, er = to_midrad(elo, ehi)
    out = fm - em
    rad = up(fr + er + up(np.abs(out) * 2 * U) + TINY)
    return out, rad


def residual(par, n, u, ru, exact):
    """Enclosure (mid, rad) of F(u') = sum_p w_p phi(x_p) - integral, for all u' in u +- ru."""
    if par.mode == "stored" and not par.cons and STORED_FAST:
        return stored_residual(par, n, u, ru, exact)
    if par.mode == "stored" and not par.cons:
        rows = max(1, STORED_PAIR_LIMIT // len(par.const))
        if len(par.idx) > rows:
            # Split by moments so each math.fsum still sees every node in its original order.
            mid = np.empty(len(par.idx))
            rad = np.empty_like(mid)
            block = copy(par)
            for start in range(0, len(par.idx), rows):
                part = slice(start, start + rows)
                block.idx = par.idx[part]
                mid[part], rad[part] = residual(block, n, u, ru, exact[part])
            return mid, rad
    w0, wr, c0, cr = par.points(u, ru)
    wlo = dn(w0 - wr)
    whi = up(w0 + wr)
    # the products are filled per block of points: only the two result arrays have the full size
    npts = c0.shape[0]
    plo = None
    phi = None
    for s, e, ((flo, fhi), _) in enclosure_blocks(par, n, c0, cr, False):
        if plo is None:
            plo = np.empty((flo.shape[0], npts))
            phi = np.empty((flo.shape[0], npts))
        plo[:, s:e], phi[:, s:e] = iv_mul(flo, fhi, wlo[None, s:e], whi[None, s:e])
        del flo, fhi
    return _residual_from_products(par, u, ru, exact, plo, phi)


def _residual_from_products(par, u, ru, exact, plo, phi):
    """Reduce the weighted basis intervals in the original point order."""
    # math.fsum is correctly rounded, so one outward step encloses the exact sum of the bounds
    slo = dn(np.array([math.fsum(row) for row in plo]))
    shi = up(np.array([math.fsum(row) for row in phi]))
    s, rad = to_midrad(slo, shi)
    if par.dom not in LEGENDRE and par.mode != "stored":
        exact = [VOL[par.dom] if sum(a) == 0 else Fraction(0) for a in par.idx]
    elo = np.array([frac_lo(q) for q in exact])
    ehi = np.array([frac_hi(q) for q in exact])
    em, er = to_midrad(elo, ehi)
    fm = s - em
    fr = up(rad + er + up(np.abs(fm) * 2 * U) + TINY)
    if par.cons:
        cm = []
        cr = []
        for row in par.cons:
            q = sum(c * Fraction(float(u[k])) for k, c in row) - 1
            lo = frac_lo(q)
            hi = frac_hi(q)
            m0, r0 = to_midrad(np.array([lo]), np.array([hi]))
            rr = sum(abs(c) * float(ru[k]) for k, c in row)
            cm.append(float(m0[0]))
            cr.append(float(up(up(r0[0] + rr) * (1 + 4 * U))))
        fm = np.concatenate([fm, cm])
        fr = np.concatenate([fr, cr])
    return fm, fr


# Largest number of (basis function, point) pairs for which the residual at the centre is summed exactly.
EXACT_PAIRS = int(os.environ.get("VR_EXACT_PAIRS", "4000000"))
# Box domains: retry a failed Krawczyk test of a symmetric rule with exact summation up to this many pairs.
BOX_EXACT_RETRY_PAIRS = 50_000_000
# Triangle and tetrahedron: the stronger double-word centre pass uses exact
# integer sums, but streams point blocks rather than allocating every
# function/point pair simultaneously. Its previous fixed 150M-pair default
# unnecessarily excluded large, memory-feasible systems. An explicit pair
# limit remains an optional work-budget restriction (0 disables the retry).
_dw_pair_limit = os.environ.get("VR_SIMPLEX_DW_PAIRS")
SIMPLEX_DW_PAIRS = None if _dw_pair_limit is None else int(_dw_pair_limit)
if SIMPLEX_DW_PAIRS is not None and SIMPLEX_DW_PAIRS < 0:
    raise ValueError("VR_SIMPLEX_DW_PAIRS must be nonnegative")


def simplex_dw_workspace_bytes(par, n, workers):
    """Conservative estimated peak bytes for the stronger simplex retry.

    The QR/solve and Krawczyk phases hold dense equation/unknown matrices.
    Enclosures stream PKD point blocks; exact summation streams each worker's
    integer totals and Jacobi factors, not the entire node-by-basis table.
    Count simultaneous temporaries, worker transfers and overhead. This is
    resource planning only: it neither changes the equations nor the proof.
    """
    moments = len(par.idx)
    rows = moments + len(par.cons)
    cols = len(par.u0)
    points = len(par.const)
    dense = 8 * rows * cols
    square = 8 * rows * rows
    # QR, selected-column matrices, SVD fallback and solve workspace.
    linear = max(4 * dense + square, 2 * dense + 3 * square)
    blocks = (points + POINT_BLOCK - 1) // POINT_BLOCK
    block_pairs = moments * min(points, POINT_BLOCK)
    # Match the existing tetra enclosure worker estimates; one active worker
    # is still needed when the block cannot be parallelised.
    one_block = (64 << 20) + 1024 * block_pairs + 512 * min(block_pairs, PKD_TILE_PAIRS)
    block_workers = max(1, min(workers, blocks, (2 << 30) // one_block))
    if par.dom != "tetra":
        block_workers = 1
    enclosure = square + 3 * dense + block_workers * one_block
    # Worst binary64 dyadic denominator has 1074 bits. Include coordinate
    # magnitude and generous coefficient growth allowance per polynomial degree.
    high = max((math.frexp(abs(float(v)))[1] for v in par.u0), default=0)
    bits = (n + 2) * (1074 + max(0, high) + 16 + 4 * (n + 1).bit_length())
    integer_bytes = 64 + 4 * ((bits + 29) // 30)
    # Exact workers retain weighted sums and two Jacobi-factor tables (plus
    # temporary factors / serialized results), not an M-by-N integer array.
    per_worker = (64 << 20) + (2 * moments + 3 * (n + 1)**2) * integer_bytes
    integer_pool = min(points, workers) * per_worker + points * 1024
    exact = 2 * dense + square + integer_pool
    peak = max(linear, enclosure, exact)
    # Extra margin for allocator/native-library temporaries, Python state and
    # block-local arrays beyond the explicit accounting above.
    return (5 * peak + 3) // 4 + (128 << 20)


def simplex_dw_retry_jobs(par, n):
    """Return a memory-feasible worker count, or zero to skip the stronger pass."""
    if par.dom not in ("triangle", "tetra") or par.mode == "stored":
        return 0
    pairs = len(par.idx) * len(par.const)
    if SIMPLEX_DW_PAIRS is not None and pairs > SIMPLEX_DW_PAIRS:
        return 0
    code_dir = os.path.join(ROOT, "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from search_memory import workspace_budget_bytes
    budget = workspace_budget_bytes()
    # Resource estimates increase with the worker count. Use fewer workers
    # rather than discarding an otherwise feasible exact proof.
    lo, hi = 0, min(JOBS, len(par.const))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if simplex_dw_workspace_bytes(par, n, mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


# ---------------------------------------------------------------- double-word residual at the centre
#
# A double word is a pair of floats (h, l) with the value h + l (about 32 digits). Every value here is a triple
# (h, l, E) of numpy arrays: E is a rigorous bound of |true value - (h + l)|. The operations use only error-free
# transformations (two_sum, two_prod: exact results, no conditions besides no overflow and no underflow) and a few
# ordinary float operations whose rounding is bounded with the standard model |fl(x op y) - x op y| <= U |x op y|
# and, for a sum of m exact floats computed left to right, |error| <= gamma(m - 1) sum |x_i| (Higham, Accuracy and
# Stability of Numerical Algorithms, 2nd ed., section 4.2). Underflow adds at most a few units of 2^-1074 per
# operation, covered by TINY. The bounds E are sums and products of nonnegative floats; each formula has fewer than
# 2^12 operations, so multiplying by DW_SAFE = 1 + 2^-40 and one step up encloses its exact value.
# Used for the residual of box rules at the centre (dw_centre_residual_box): the Legendre values come from exact
# integer recurrences and are rounded to double words; only the products and sums over the nodes are double-word
# operations. (A double-word recurrence itself is no good: bounding its error by absolute values grows like
# (1 + sqrt 2)^k.) Same purpose as the exact integer sums, an enclosure of F at the centre far narrower than one
# rounding of F, but numpy operations instead of Python integers with thousands of bits.

DW_SAFE = 1.0 + 2.0 ** -40
# Values larger than this are refused (two_prod splits need |x| < 2^996; products of factors must not overflow).
DW_MAX = 2.0 ** 300


def two_sum(a, b):
    """s + e = a + b exactly, s = fl(a + b) (Knuth)."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _split(a):
    c = 134217729.0 * a
    hi = c - (c - a)
    return hi, a - hi


def two_prod(a, b):
    """p + e = a * b exactly (if no underflow), p = fl(a * b) (Dekker, Veltkamp splitting; no FMA needed)."""
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def dw_bound(x):
    """Rigorous upper bound of a nonnegative error formula computed in floats."""
    return up(x * DW_SAFE + TINY)


def dw_const(x):
    x = np.asarray(x, dtype=float)
    return x, np.zeros_like(x), np.zeros_like(x)


def dw_add(a, b):
    ah, al, ea = a
    bh, bl, eb = b
    s, e = two_sum(ah, bh)
    t = (al + bl) + e
    h, l = two_sum(s, t)
    # t = al + bl + e + delta with |delta| <= gamma(2) (|al| + |bl| + |e|); h + l = s + t exactly
    err = ea + eb + gamma(2) * (np.abs(al) + np.abs(bl) + np.abs(e))
    return h, l, dw_bound(err)


def dw_mul(a, b):
    ah, al, ea = a
    bh, bl, eb = b
    p, e = two_prod(ah, bh)
    t1 = ah * bl
    t2 = al * bh
    t3 = al * bl
    c = (t1 + t2) + t3
    d = e + c
    h, l = two_sum(p, d)
    # c = ah bl + al bh + al bl + delta1, |delta1| <= gamma(3) (|ah bl| + |al bh| + |al bl|) (+ underflow);
    # d = e + c + delta2, |delta2| <= U (|e| + |c|); h + l = p + d exactly, p + e = ah bh exactly
    aa = np.abs(ah) + np.abs(al)
    ab = np.abs(bh) + np.abs(bl)
    op = gamma(3) * (np.abs(ah) * np.abs(bl) + np.abs(al) * np.abs(bh) + np.abs(al) * np.abs(bl)) + U * (np.abs(e) + np.abs(c)) + 8 * TINY
    err = aa * eb + ab * ea + ea * eb + op
    return h, l, dw_bound(err)


def dw_mulf(a, f):
    """Double word times an exact float (array or scalar)."""
    ah, al, ea = a
    f = np.asarray(f, dtype=float)
    p, e = two_prod(ah, f)
    t = al * f
    d = e + t
    h, l = two_sum(p, d)
    af = np.abs(f)
    op = U * np.abs(al) * af + U * (np.abs(e) + np.abs(t)) + 4 * TINY
    return h, l, dw_bound(af * ea + op)


def dw_sum_last(a):
    """Sum over the last axis by pairwise double-word additions."""
    h, l, e = a
    while h.shape[-1] > 1:
        m = h.shape[-1]
        if m % 2:
            z = np.zeros(h.shape[:-1] + (1,))
            h = np.concatenate([h, z], axis=-1)
            l = np.concatenate([l, z], axis=-1)
            e = np.concatenate([e, z], axis=-1)
            m += 1
        h, l, e = dw_add((h[..., :m // 2], l[..., :m // 2], e[..., :m // 2]), (h[..., m // 2:], l[..., m // 2:], e[..., m // 2:]))
    return h[..., 0], l[..., 0], e[..., 0]


def dw_ok(*vals):
    """All parts finite and well below overflow (the error-free transformations need that)."""
    for v in vals:
        for part in v:
            if not np.all(np.isfinite(part)) or np.any(np.abs(part) > DW_MAX):
                return False
    return True


def dw_from_ratio(num, den):
    """The rational num / den (integers, den > 0) as a double word (h, l) with a rigorous bound of |q - h - l|.

    Python's int / int is correctly rounded, so h and l are the nearest floats of q and of the remainder."""
    h = num / den
    hn, hd = h.as_integer_ratio()
    rem_den = den * hd
    rem_num = num * hd - hn * den
    l = rem_num / rem_den
    # |remainder - l| <= U |remainder| <= 2 U |l| (+ underflow)
    return h, l, float(up(2 * U * abs(l) + TINY))


def dw_centre_residual_box(par, n, u, exact):
    """Enclosure (mid, rad) of F(u) on a box domain: exact Legendre values at the nodes, rounded to double
    words (relative error about 1e-32), then the weighted sums over the nodes in double-word arithmetic with
    rigorous error bounds (vectorised over basis functions and nodes). Returns None if out of range.

    The Legendre values come from the exact integer recurrence of exact_centre_residual, once per distinct
    absolute coordinate (P_k(-x) = (-1)^k P_k(x)). Rounding them to double words keeps the enclosure about as
    narrow as the exact sum (both far below one rounding of F); the expensive part of the exact sum, the products
    of integers with thousands of bits for every basis function and node, is replaced by numpy operations."""
    d = DIM[par.dom]
    npts = par.const.shape[0]
    w = u[par.widx].astype(float)
    cq = exact_coords(par, u)
    vals = sorted(set(abs(v) for row in cq for v in row))
    pos = {v: i for i, v in enumerate(vals)}
    E = 0
    for v in vals:
        E = max(E, v.denominator.bit_length() - 1)
    one = 1 << E
    fact = [math.factorial(k) for k in range(n + 1)]
    th = np.empty((len(vals), n + 1))
    tl = np.empty((len(vals), n + 1))
    te = np.empty((len(vals), n + 1))
    for i, v in enumerate(vals):
        x = int(v * one)
        Q = [1, x]
        for k in range(1, n):
            Q.append((2 * k + 1) * x * Q[k] - ((k * k * Q[k - 1]) << (2 * E)))
        for k in range(n + 1):
            th[i, k], tl[i, k], te[i, k] = dw_from_ratio(Q[k], fact[k] << (k * E))
    # per coordinate: row of the table and the sign (-1)^k for negative coordinates
    rowi = np.array([[pos[abs(v)] for v in row] for row in cq])
    neg = np.array([[v < 0 for v in row] for row in cq])
    A = np.array(par.idx, dtype=int)
    if not dw_ok((th, tl, te), dw_const(w)):
        return None
    rows = max(1, int(DW_BLOCK // max(1, npts)))
    lo = []
    hi = []
    for b0 in range(0, len(A), rows):
        Ab = A[b0:b0 + rows]
        prod = None
        for c in range(d):
            ri = rowi[:, c][None, :]
            k = Ab[:, c][:, None]
            sg = np.where(neg[:, c][None, :] & (k % 2 == 1), -1.0, 1.0)
            f = (th[ri, k] * sg, tl[ri, k] * sg, te[ri, k])
            prod = dw_mulf(f, w[None, :]) if prod is None else dw_mul(prod, f)
        S = dw_sum_last(prod)
        for r in range(len(Ab)):
            mid = Fraction(float(S[0][r])) + Fraction(float(S[1][r]))
            rad = Fraction(float(S[2][r]))
            ex = exact[b0 + r]
            lo.append(frac_lo(mid - rad - ex))
            hi.append(frac_hi(mid + rad - ex))
    return append_cons(par, u, *to_midrad(np.array(lo), np.array(hi)))


def append_cons(par, u, fm, fr):
    """Append the exact enclosures of the linear equations par.cons to (fm, fr)."""
    if not par.cons:
        return fm, fr
    cm = []
    crr = []
    for row in par.cons:
        qq = sum(c * Fraction(float(u[k])) for k, c in row) - 1
        m0, r0 = to_midrad(np.array([frac_lo(qq)]), np.array([frac_hi(qq)]))
        cm.append(float(m0[0]))
        crr.append(float(r0[0]))
    return np.concatenate([fm, cm]), np.concatenate([fr, crr])


# Elements (basis functions x points) per block of the double-word residual (memory: about 40 arrays of this size).
DW_BLOCK = int(os.environ.get("VR_DW_BLOCK", "400000"))


def exact_coords(par, u):
    """The node coordinates const + sum coef u[k] as exact fractions: list over points of lists over c."""
    d = DIM[par.dom]
    cq = []
    for p_ in range(par.const.shape[0]):
        row = []
        for c in range(d):
            v = Fraction(float(par.const[p_, c]))
            for t in range(par.kidx.shape[2]):
                k = int(par.kidx[p_, c, t])
                if k >= 0:
                    v += Fraction(float(par.coef[p_, c, t])) * Fraction(float(u[k]))
            row.append(v)
        cq.append(row)
    return cq


def _pyramid_exact_sums(job):
    """Exact integer sums of w_p * G^x_i G^y_j G^z_{i+j,k} over a chunk of nodes (a worker job of
    exact_centre_residual_pyramid). Returns the sums per basis function (in the order of idx) and the denominators."""
    n, idx, xi, wi, one = job
    tot = [0] * len(idx)
    by_i = {}
    for pos, (i, j, k) in enumerate(idx):
        by_i.setdefault(i, {}).setdefault(j, []).append((k, pos))
    Kx = _jacobi_coeffs(0, n)[4][:n + 1]
    Kz = {}
    ms = sorted({i + j for i, j, _ in idx})
    for m in ms:
        Kz[m] = _jacobi_coeffs(2 * m + 2, n - m)[4][:n - m + 1]
    for p in range(len(xi)):
        x, y, z = xi[p]
        s = one - z
        gx, _ = homog_jacobi_raw(0, x, s, n)
        gy, _ = homog_jacobi_raw(0, y, s, n)
        gz = {m: homog_jacobi_raw(2 * m + 2, 2 * z - one, one, n - m)[0] for m in ms}
        w = wi[p]
        for i, row in by_i.items():
            t = w * gx[i]
            for j, ks in row.items():
                u = t * gy[j]
                g = gz[i + j]
                for k, pos in ks:
                    tot[pos] += u * g[k]
    return tot, Kx, Kz


def exact_centre_residual_pyramid(par, n, u, ulo=None):
    """Enclosure (mid, rad) of F(u) at the single point u (or the double-word centre u + ulo) for the pyramid in
    the orthogonal Jacobi basis phi_ijk = H_i(x, 1-z) H_j(y, 1-z) H_k^(2i+2j+2)(2z-1), from exact integer arithmetic
    (homog_jacobi_raw). The floats are dyadic rationals, so only the final conversion to floats rounds."""
    npts = par.const.shape[0]
    uq = [Fraction(float(v)) + (0 if ulo is None else Fraction(float(w))) for v, w in zip(u, u if ulo is None else ulo)]
    wq = [uq[k] for k in par.widx]
    cq = []
    for p_ in range(npts):
        row = []
        for c in range(3):
            v = Fraction(float(par.const[p_, c]))
            for t in range(par.kidx.shape[2]):
                k = int(par.kidx[p_, c, t])
                if k >= 0:
                    v += Fraction(float(par.coef[p_, c, t])) * uq[k]
            row.append(v)
        cq.append(row)
    E = max([v.denominator.bit_length() - 1 for row in cq for v in row] + [0])
    Ew = max([v.denominator.bit_length() - 1 for v in wq] + [0])
    one = 1 << E
    wi = [int(v * (1 << Ew)) for v in wq]
    xi = [[int(v * one) for v in row] for row in cq]
    idx = [tuple(int(k) for k in a) for a in par.idx]
    chunk = 1 + npts // max(1, JOBS)
    jobs = [(n, idx, xi[c0:c0 + chunk], wi[c0:c0 + chunk], one) for c0 in range(0, npts, chunk)]
    if JOBS > 1 and npts >= POOL_MIN_POINTS and len(jobs) > 1:
        import concurrent.futures
        with concurrent.futures.ProcessPoolExecutor(max_workers=JOBS) as pool:
            parts = list(pool.map(_pyramid_exact_sums, jobs))
    else:
        parts = [_pyramid_exact_sums(job) for job in jobs]
    tot = [0] * len(idx)
    for part in parts:
        for k in range(len(idx)):
            tot[k] += part[0][k]
    Kx, Kz = parts[0][1], parts[0][2]
    lo = []
    hi = []
    for k, (i, j, kk) in enumerate(idx):
        q = Fraction(tot[k], 8 * Kx[i] * Kx[j] * Kz[i + j][kk] << (E * (i + j + kk) + Ew))
        q -= pyramid_basis_integrals([(i, j, kk)])[0]
        lo.append(frac_lo(q))
        hi.append(frac_hi(q))
    fm, fr = to_midrad(np.array(lo), np.array(hi))
    if par.cons:
        raise ValueError("pyramid exact residual: constraints not supported")
    return fm, fr


def exact_centre_residual(par, n, u, exact, ulo=None):
    """Enclosure (mid, rad) of F(u) at the single point u on a box domain, from exact integer arithmetic.
    With ulo the point is the double-word centre u + ulo (also a dyadic rational).

    The floats u are dyadic rationals, so with Q_k = k! P_k (recurrence Q_{k+1} = (2k+1) x Q_k - k^2 Q_{k-1})
    every term w_p Q_a(x_p) Q_b(y_p) ... is an integer over a common power of two. The sum is exact; only the
    final conversion to a float interval rounds. The interval residual of residual() carries the rounding
    errors of the basis values (about 1e-14 at high degree), which made the Krawczyk box needlessly large."""
    if getattr(par, "pyramid_basis", False):
        return exact_centre_residual_pyramid(par, n, u, ulo)
    d = DIM[par.dom]
    npts = par.const.shape[0]
    uq = [Fraction(float(v)) + (0 if ulo is None else Fraction(float(w))) for v, w in zip(u, u if ulo is None else ulo)]
    wq = [uq[k] for k in par.widx]
    cq = []
    for p_ in range(npts):
        row = []
        for c in range(d):
            v = Fraction(float(par.const[p_, c]))
            for t in range(par.kidx.shape[2]):
                k = int(par.kidx[p_, c, t])
                if k >= 0:
                    v += Fraction(float(par.coef[p_, c, t])) * uq[k]
            row.append(v)
        cq.append(row)
    E = 0
    for v in wq:
        E = max(E, v.denominator.bit_length() - 1)
    for row in cq:
        for v in row:
            E = max(E, v.denominator.bit_length() - 1)
    one = 1 << E
    wi = [int(v * one) for v in wq]
    xi = [[int(v * one) for v in row] for row in cq]
    idx = [tuple(int(k) for k in a) for a in par.idx]
    # Nodes with the same weight and the same absolute coordinates up to order (an orbit of a symmetric rule)
    # share their Legendre values: x_c = s_c r_pi(c) with signs s_c and a permutation pi of the sorted absolute
    # values r, and Q_k(-x) = (-1)^k Q_k(x) holds exactly for the integer recurrence. So
    # w Q_a(x) = w (prod_c s_c^a_c) prod_c Q_a_c(r_pi(c)), and the sign sums of all nodes with the same pi are
    # added first (small integers, often 0). The sum is the same exact integer, with fewer big products.
    groups = {}
    for p_ in range(npts):
        r = tuple(sorted((abs(v) for v in xi[p_]), reverse=True))
        free = list(range(d))
        pi = []
        mask = 0
        for c in range(d):
            v = xi[p_][c]
            j = next(j for j in free if r[j] == abs(v))
            free.remove(j)
            pi.append(j)
            if v < 0:
                mask |= 1 << c
        g = groups.setdefault((wi[p_], r), {})
        key = tuple(pi)
        g.setdefault(key, {})
        g[key][mask] = g[key].get(mask, 0) + 1
    glist = [(w, r, perms) for (w, r), perms in groups.items()]
    # the weighted sums are exact integers, so splitting the orbits into chunks (worker processes) gives the same sums
    if sum(len(perms) for w, r, perms in glist) > 0.75 * npts:
        # (almost) no symmetry: the plain sum over the nodes has less overhead
        worker = _exact_box_sums_plain
        chunk = 1 + npts // max(1, JOBS)
        jobs = [(n, E, idx, xi[c0:c0 + chunk], wi[c0:c0 + chunk]) for c0 in range(0, npts, chunk)]
    else:
        worker = _exact_box_sums
        chunk = 1 + len(glist) // max(1, JOBS)
        jobs = [(n, E, idx, glist[c0:c0 + chunk]) for c0 in range(0, len(glist), chunk)]
    if JOBS > 1 and npts >= POOL_MIN_POINTS and len(jobs) > 1:
        import concurrent.futures
        with concurrent.futures.ProcessPoolExecutor(max_workers=JOBS) as pool:
            parts = list(pool.map(worker, jobs))
    else:
        parts = [worker(job) for job in jobs]
    fact = [math.factorial(k) for k in range(n + 1)]
    lo = []
    hi = []
    for kk, (a, ex) in enumerate(zip(par.idx, exact)):
        tot = 0
        for part in parts:
            tot += part[kk]
        den = 1 << (E * (1 + sum(a)))
        for k in a:
            den *= fact[k]
        q = Fraction(tot, den) - ex
        lo.append(frac_lo(q))
        hi.append(frac_hi(q))
    return to_midrad(np.array(lo), np.array(hi))


def _exact_box_sums_plain(job):
    """Exact integer sums sum_p w_p Q_a1(x_p1) ... Q_ad(x_pd) over a chunk of nodes for exact_centre_residual
    (a worker job; pure function of its arguments)."""
    n, E, idx, xi, wi = job
    d = len(idx[0]) if idx else 0
    tabs = []
    for c in range(d):
        col = []
        for row in xi:
            x = row[c]
            Q = [1, x]
            for k in range(1, n):
                Q.append((2 * k + 1) * x * Q[k] - ((k * k * Q[k - 1]) << (2 * E)))
            col.append(Q)
        tabs.append(col)
    tot = []
    for a in idx:
        t = 0
        for p_ in range(len(wi)):
            term = wi[p_]
            for c in range(d):
                term *= tabs[c][p_][a[c]]
            t += term
        tot.append(t)
    return tot


def _exact_box_sums(job):
    """Exact integer sums sum_p w_p Q_a1(x_p1) ... Q_ad(x_pd) over a chunk of orbits for exact_centre_residual
    (a worker job; pure function of its arguments). glist: (weight, sorted absolute coordinates, {pi: {sign mask: count}})."""
    n, E, idx, glist = job
    d = len(idx[0]) if idx else 0
    tot = [0] * len(idx)
    odd = [sum(1 << c for c in range(d) if a[c] % 2) for a in idx]
    qcache = {}
    for w, r, perms in glist:
        tabs = []
        for x in r:
            if x not in qcache:
                Q = [1, x]
                for k in range(1, n):
                    Q.append((2 * k + 1) * x * Q[k] - ((k * k * Q[k - 1]) << (2 * E)))
                qcache[x] = Q
            tabs.append(qcache[x])
        # sign sum of every permutation for each parity pattern of the index (2^d small integers)
        items = []
        for pi, masks in perms.items():
            sgv = [sum(-cnt if bin(mask & om).count("1") % 2 else cnt for mask, cnt in masks.items()) for om in range(1 << d)]
            items.append(([tabs[pi[c]] for c in range(d)], sgv))
        for kk, a in enumerate(idx):
            om = odd[kk]
            t = 0
            for tb, sgv in items:
                sg = sgv[om]
                if sg == 0:
                    continue
                term = sg * tb[0][a[0]]
                for c in range(1, d):
                    term *= tb[c][a[c]]
                t += term
            if t:
                tot[kk] += w * t
    return tot


def homog_jacobi_raw(alpha, a, s, N):
    """Integer recurrence of homog_jacobi_int for A = a / 2^E, S = s / 2^E (a, s integers, E fixed by the caller):
    returns G (list of N + 1 integers) and K such that H_m = S^m P_m^(alpha,0)(A / S) = G[m] / (2 K[m] 2^(m E))."""
    G = [2, (alpha + 2) * a + alpha * s]
    ss = s * s
    a1t, a2t, a3t, cst, K = _jacobi_coeffs(alpha, N)
    for m in range(1, N):
        G.append((a2t[m] * s + a3t[m] * a) * G[m] - cst[m] * ss * G[m - 1])
    return G[:N + 1], K[:N + 1]


def _exact_centre_sums(job):
    """Exact integer sums over a chunk of nodes for exact_centre_residual_simplex (a worker job).

    Returns the list of sums (one per basis function) and the denominators K of the Jacobi factors
    (they depend only on alpha and the degree, not on the node)."""
    dom, n, idx, xi, wi, one = job
    tot = [0] * len(idx)
    Kr = {}
    first = sorted({a[0] for a in idx})

    # Common integer scaling lets us distribute the products without
    # rounding. Only identical integer coordinates share a factor.
    def weighted_q(points, s):
        sums = [0] * (n + 1)
        for p in points:
            q, _ = homog_jacobi_raw(0, 2 * xi[p][0] - s, s, n)
            w = wi[p]
            for i in first:
                sums[i] += w * q[i]
        return sums

    Kq = _jacobi_coeffs(0, n)[4][:n + 1]
    if dom == "triangle":
        # Sum w Q_i at each y before multiplying by R_ij(y).
        order = sorted(range(len(xi)), key=lambda p: xi[p][1])
        for y, points in groupby(order, key=lambda p: xi[p][1]):
            wq = weighted_q(points, one - y)
            rr = {}
            for i in first:
                rr[i], Kr[i] = homog_jacobi_raw(2 * i + 1, 2 * y - one, one, n - i)
            for row, (i, j) in enumerate(idx):
                tot[row] += wq[i] * rr[i][j]
        return tot, Kq, Kr

    # At fixed z, every (i,j) shares the first two factors across all k.
    # Form sum_y H_ij(y,z) sum_x w Q_i(x,y,z), then apply R_(i+j,k)(z).
    Kh = {}
    pairs = sorted({(i, j) for i, j, k in idx})
    pos = {pair: p for p, pair in enumerate(pairs)}
    rows = [(pos[i, j], i + j, k) for i, j, k in idx]
    families = sorted({i + j for i, j in pairs})
    order = sorted(range(len(xi)), key=lambda p: (xi[p][2], xi[p][1]))
    for z, at_z in groupby(order, key=lambda p: xi[p][2]):
        wqh = [0] * len(pairs)
        for y, points in groupby(at_z, key=lambda p: xi[p][1]):
            wq = weighted_q(points, one - y - z)
            hh = {}
            for i in first:
                hh[i], Kh[i] = homog_jacobi_raw(2 * i + 1, 2 * y + z - one, one - z, n - i)
            for p, (i, j) in enumerate(pairs):
                wqh[p] += wq[i] * hh[i][j]
        rr = {}
        for m in families:
            rr[m], Kr[m] = homog_jacobi_raw(2 * m + 2, 2 * z - one, one, n - m)
        for row, (p, m, k) in enumerate(rows):
            tot[row] += wqh[p] * rr[m][k]
    return tot, Kq, Kh, Kr


def exact_centre_residual_simplex(par, n, u, ulo=None):
    """Enclosure (mid, rad) of F(u) at the single point u on the triangle or tetrahedron, from exact integer arithmetic.

    The PKD basis is a product of homogeneous Jacobi factors whose integer recurrences (homog_jacobi_raw) are exact
    for dyadic coordinates; with one binary exponent E for all points the denominator of a basis function is the same
    at every node, so the weighted sum over the nodes is one exact integer sum. Only the final conversion to a float
    interval rounds. The interval residual of residual() rounds every basis value (about 1e-16 relative), and this
    rounding (amplified by the inverse Jacobian) set the smallest possible Krawczyk box; at high degree the remainder
    bounds over that box were too wide for the test."""
    dom = par.dom
    d = DIM[dom]
    npts = par.const.shape[0]
    if ulo is None:
        uq = [Fraction(float(v)) for v in u]
    else:
        # double-word centre: u + ulo is still a dyadic rational, so the sums stay exact
        uq = [Fraction(float(v)) + Fraction(float(w)) for v, w in zip(u, ulo)]
    wq = [uq[k] for k in par.widx]
    cq = []
    for p_ in range(npts):
        row = []
        for c in range(d):
            v = Fraction(float(par.const[p_, c]))
            for t in range(par.kidx.shape[2]):
                k = int(par.kidx[p_, c, t])
                if k >= 0:
                    v += Fraction(float(par.coef[p_, c, t])) * uq[k]
            row.append(v)
        cq.append(row)
    E = 0
    for row in cq:
        for v in row:
            E = max(E, v.denominator.bit_length() - 1)
    one = 1 << E
    Ew = 0
    for v in wq:
        Ew = max(Ew, v.denominator.bit_length() - 1)
    wi = [int(v * (1 << Ew)) for v in wq]
    xi = [[int(v * one) for v in row] for row in cq]
    idx = par.idx
    num = {}
    # the weighted sums are exact integers, so splitting the nodes into chunks (worker processes) gives the same sums
    chunk = 1 + npts // max(1, JOBS)
    jobs = [(dom, n, idx, xi[c0:c0 + chunk], wi[c0:c0 + chunk], one) for c0 in range(0, npts, chunk)]
    if JOBS > 1 and npts >= POOL_MIN_POINTS and len(jobs) > 1:
        import concurrent.futures
        with concurrent.futures.ProcessPoolExecutor(max_workers=JOBS) as pool:
            parts = list(pool.map(_exact_centre_sums, jobs))
    else:
        parts = [_exact_centre_sums(job) for job in jobs]
    tot = [0] * len(idx)
    for part in parts:
        for k in range(len(idx)):
            tot[k] += part[0][k]
    Kq = parts[0][1]
    if dom == "triangle":
        Kr = {}
        for part in parts:
            Kr.update(part[2])
        for k, a in enumerate(idx):
            i, j = a
            num[k] = Fraction(tot[k], 4 * Kq[i] * Kr[i][j] << (E * (i + j) + Ew))
    else:
        Kh = {}
        Kr = {}
        for part in parts:
            Kh.update(part[2])
            Kr.update(part[3])
        for kk, a in enumerate(idx):
            i, j, k = a
            num[kk] = Fraction(tot[kk], 8 * Kq[i] * Kh[i][j] * Kr[i + j][k] << (E * (i + j + k) + Ew))
    lo = []
    hi = []
    for k, a in enumerate(idx):
        q = num[k] - (VOL[dom] if sum(a) == 0 else 0)
        lo.append(frac_lo(q))
        hi.append(frac_hi(q))
    fm, fr = to_midrad(np.array(lo), np.array(hi))
    if par.cons:
        cm = []
        crr = []
        for row in par.cons:
            q = sum(c * uq[k] for k, c in row) - 1
            m0, r0 = to_midrad(np.array([frac_lo(q)]), np.array([frac_hi(q)]))
            cm.append(float(m0[0]))
            crr.append(float(r0[0]))
        fm = np.concatenate([fm, cm])
        fr = np.concatenate([fr, crr])
    return fm, fr


def exact_centre_applies(par):
    if par.dom in LEGENDRE:
        limit = EXACT_PAIRS if par.exact_pair_limit is None else par.exact_pair_limit
        return not par.cons and len(par.idx) * par.const.shape[0] <= limit
    limit = EXACT_PAIRS if par.exact_pair_limit is None else par.exact_pair_limit
    return par.mode != "stored" and len(par.idx) * par.const.shape[0] <= limit


def dw_applies(par):
    return par.dom in LEGENDRE and par.mode != "stored" and not par.force_exact and not par.dw_failed


def centre_residual(par, n, u, exact):
    """Enclosure of F at the centre: double words (box rules), exact summation (if not too large), otherwise
    interval arithmetic."""
    if getattr(par, "pyramid_basis", False):
        # Existing residual sums outward interval basis products, with math.fsum.
        return residual(par, n, u, np.zeros(len(u)), exact)
    if dw_applies(par):
        r = dw_centre_residual_box(par, n, u, exact)
        if r is not None:
            return r
        par.dw_failed = True
    if exact_centre_applies(par):
        if par.dom in LEGENDRE:
            return exact_centre_residual(par, n, u, exact)
        return exact_centre_residual_simplex(par, n, u)
    return residual(par, n, u, np.zeros(len(u)), exact)


def add_cols(J, cols, vals):
    """J[:, cols] += vals where cols may repeat (all columns of vals with the same index are added).

    Same as np.add.at(J.T, cols, vals.T), which is slow for 2-d arrays: the columns are sorted, the columns
    of one index summed with np.add.reduceat, and every column of J is updated once. Only the order of the
    float additions differs; the rounding bound of jacobian() (gamma(k) for k terms) holds for every order."""
    cols = np.asarray(cols)
    if cols.size == 0:
        return
    order = np.argsort(cols, kind="stable")
    cs = cols[order]
    starts = np.flatnonzero(np.concatenate(([True], cs[1:] != cs[:-1])))
    J[:, cs[starts]] += np.add.reduceat(vals[:, order], starts, axis=1)


def dw_centre_coords(par, u, ru, c0, cr):
    """Exact coordinates of the double-word centre u + par.u_lo, and box radii around the float c0 that contain
    the boxes of radius cr around them: (cq, crb)."""
    uq = [Fraction(float(v)) + Fraction(float(w)) for v, w in zip(u, par.u_lo)]
    d = DIM[par.dom]
    cq = []
    off = np.zeros_like(c0)
    for p_ in range(par.const.shape[0]):
        row = []
        for c in range(d):
            v = Fraction(float(par.const[p_, c]))
            for t in range(par.kidx.shape[2]):
                k = int(par.kidx[p_, c, t])
                if k >= 0:
                    v += Fraction(float(par.coef[p_, c, t])) * uq[k]
            row.append(v)
            # float() of a Fraction is correctly rounded, one step up bounds the distance
            off[p_, c] = float(abs(v - Fraction(float(c0[p_, c]))))
        cq.append(row)
    crb = up(cr + up(off))
    crb = up(crb * (1 + 4 * U))
    return cq, crb


def jacobian(par, n, u, ru, dw_centre=False, *, midpoint_only=False, products=None):
    """Enclosure (mid, rad) of dF/du over the box u +- ru: shape (equations, unknowns).

    For numerical refinement and preconditioning, midpoint_only returns (mid, None).
    It preserves the interval endpoints, midpoint arithmetic and column addition order.
    If products is supplied, also fill the two weighted basis arrays for residual()
    from the original interval endpoints, before taking midpoints.
    The Krawczyk inclusion test always requests the full enclosure.

    With dw_centre (simplex, par.u_lo set) the box is u + u_lo +- ru around the double-word centre: the Taylor forms
    of the basis are taken at its exact coordinates, so the enclosure is not widened by |u_lo| (only the third
    derivatives are enclosed over u +- (|u_lo| + ru), and the weights over w +- (|w_lo| + wr)).

    The basis enclosure is computed per block of points and added to the result at once, so the enclosures of
    values and gradients (several arrays of equations x points) never exist for all points together."""
    d = DIM[par.dom]
    w0, wr, c0, cr = par.points(u, ru)
    cq = None
    crb = None
    if dw_centre:
        cq, crb = dw_centre_coords(par, u, ru, c0, cr)
        wr = up(wr + up(np.abs(par.u_lo[par.widx])))
    q = len(u)
    M = len(par.idx)
    # Reserve the constraint rows once. Their derivatives are exact, so
    # only the moment rows participate in the roundoff bound below.
    shape = (M + len(par.cons), q)
    Jm = np.zeros(shape)
    Jr = None
    if not midpoint_only:
        Jabs = np.zeros((M, q))
        Jr = np.zeros(shape)
        cnt = np.zeros(q)

    def accumulate(cols, lo, hi):
        if midpoint_only:
            add_cols(Jm[:M], cols, midpoint(lo, hi))
            return
        m, r = to_midrad(lo, hi)
        add_cols(Jm[:M], cols, m)
        add_cols(Jabs, cols, np.abs(m))
        add_cols(Jr[:M], cols, r)
        np.add.at(cnt, cols, 1)

    wlo = dn(w0 - wr)
    whi = up(w0 + wr)
    for s, e, ((flo, fhi), grads) in enclosure_blocks(par, n, c0, cr, True, cq, crb):
        if products is not None:
            products[0][:, s:e], products[1][:, s:e] = iv_mul(flo, fhi, wlo[None, s:e], whi[None, s:e])
        accumulate(par.widx[s:e], flo, fhi)
        del flo, fhi
        for c in range(d):
            glo, ghi = grads[c]
            for t in range(par.kidx.shape[2]):
                free = par.kidx[s:e, c, t] >= 0
                if not np.any(free):
                    continue
                sg = par.coef[s:e, c, t]
                tlo, thi = iv_mul(glo, ghi, (sg * wlo[s:e])[None, :], (sg * whi[s:e])[None, :])
                accumulate(par.kidx[s:e, c, t][free], tlo[:, free], thi[:, free])
        del grads
    if not midpoint_only:
        # Jr = up(Jr * (1 + gamma(k + 2)) + gamma(k) * Jabs * (1 + gamma(k + 2)) + k * TINY), in place
        k = max(1.0, float(cnt.max()))
        radii = Jr[:M]
        radii *= (1 + gamma(k + 2))
        Jabs *= gamma(k)
        Jabs *= (1 + gamma(k + 2))
        radii += Jabs
        del Jabs
        radii += k * TINY
        np.nextafter(radii, INF, out=radii)
    for i, row in enumerate(par.cons, start=M):
        for kk, c in row:
            Jm[i, kk] += c
    return Jm, Jr


# ---------------------------------------------------------------- Krawczyk test


def greedy_pivots(B, k):
    """k column indices of B chosen greedily (Gram-Schmidt with column pivoting)."""
    R = B.copy()
    work = _outer_workspace(R)
    chosen = []
    for _ in range(k):
        nr = np.einsum("ij,ij->j", R, R)
        nr[chosen] = -1
        j = int(np.argmax(nr))
        chosen.append(j)
        qv = R[:, j] / max(math.sqrt(max(nr[j], 0.0)), 1e-300)
        _subtract_outer(R, qv, qv @ R, work)
    return chosen


def pivot_columns(J, M):
    """M columns of the M x q matrix J that form a well-conditioned square matrix.

    For small null spaces, choose q - M columns to leave out by pivoting on
    their basis rows. For wide systems choose M columns directly by pivoted
    QR. Both are heuristics; the proof itself does not depend on the choice."""
    q = J.shape[1]
    Js = J / np.maximum(np.linalg.norm(J, axis=0), 1e-300)
    if q >= 2 * M:
        # A highly redundant system has a much wider null space than its
        # row space. Direct column-pivoted QR selects M columns without
        # allocating the q x (q-M) null-space matrix. Selection is only
        # heuristic; the complete selected Jacobian is enclosed below.
        from scipy.linalg import qr
        _, _, order = qr(Js, mode="economic", pivoting=True, overwrite_a=True, check_finite=False)
        return np.sort(order[:M])
    # orthonormal basis of the null space of Js: the last q - M columns of Q in Js^T = Q R, obtained by
    # applying the Householder reflectors to unit vectors (Q, a q x q matrix, is not formed)
    h, tau = np.linalg.qr(Js.T, mode="raw")
    del Js
    N = np.zeros((q, q - M))
    N[np.arange(M, q), np.arange(q - M)] = 1.0
    N = householder_apply(h, tau, N)
    del h, tau
    drop = set(greedy_pivots(N.T, q - M))
    return np.array([j for j in range(q) if j not in drop])


def abs_matvec(C, v):
    """|C| v for a float matrix C and a vector v, in blocks of rows (no copy of |C|)."""
    out = np.empty(C.shape[0])
    for s in range(0, C.shape[0], ROW_BLOCK):
        out[s:s + ROW_BLOCK] = np.abs(C[s:s + ROW_BLOCK]) @ v
    return out


def krawczyk(par, n, exact, tries=(1.5, 3.0, 10.0, 1e2, 1e4), rerun=True):
    """Krawczyk test (see _krawczyk). If it fails with the preconditioner kept from refine(), it is repeated
    once with the Jacobian computed at the centre, so the reuse never changes a verdict (rerun=False: not
    repeated, for a first pass that is followed by a better one anyway)."""
    reused = par.j_pre is not None
    k = _krawczyk(par, n, exact, tries)
    if reused and rerun and not k["proved"]:
        par.j_pre = None
        k = _krawczyk(par, n, exact, tries)
    return k


def _krawczyk(par, n, exact, tries):
    """Try to prove a zero of F near u0. Returns a dict with the result.

    Memory: besides the Jacobian enclosure (two arrays equations x unknowns) only the approximate inverse C and
    the selected columns of the Jacobian (midpoint, radius) are held as full matrices. The product C A is
    formed per block of rows and reduced to its row sums at once."""
    u0 = par.u0
    q = len(u0)
    M = len(par.idx) + len(par.cons)
    if q < M:
        return dict(proved=False, reason="more equations (%d) than unknowns (%d)" % (M, q))
    zero = np.zeros(q)
    enc = par.centre_enc
    if enc is not None and np.array_equal(enc[0], u0):
        # the same enclosure that centre_residual() would return, kept from refine()
        Fm, Fr = enc[1], enc[2]
    else:
        Fm, Fr = centre_residual(par, n, u0, exact)
    # The preconditioner C only has to be an approximate inverse: the Krawczyk test is rigorous for every
    # float matrix C. The Jacobian at the centre before refine() (it moved by about 1e-14) serves as well.
    if par.j_pre is not None and par.j_pre.shape == (M, q):
        J0m = par.j_pre
        par.j_pre = None
    else:
        J0m, _ = jacobian(par, n, u0, zero, midpoint_only=True)
    # Scale the unknowns so that all Jacobian columns have comparable size: the Krawczyk box is a cube
    # in the scaled variables. A node with a tiny weight then gets a correspondingly wider box for its
    # coordinates, which hardly influence the moments. Powers of two keep the scaling exact.
    cn = np.linalg.norm(J0m, axis=0)
    ref = float(np.median(cn[cn > 0])) if np.any(cn > 0) else 1.0
    sc = np.where(cn > 0, ref / np.maximum(cn, 1e-300), 1.0)
    sc = np.exp2(np.round(np.log2(np.clip(sc, 2.0 ** -20, 2.0 ** 40))))
    if q > M:
        # keep q - M unknowns fixed at their values: choose M well-conditioned columns (greedy pivoting)
        sel = pivot_columns(J0m, M)
    else:
        sel = np.arange(q)
    # z -> u = u0 + V z with V[sel[k], k] = vs[k]; the products below are exact (powers of two)
    vs = sc[sel]
    A0 = J0m[:, sel]
    del J0m
    A0 *= vs
    rows_a0 = abs_matvec(A0, np.ones(A0.shape[1]))
    try:
        C = np.linalg.inv(A0)
    except np.linalg.LinAlgError:
        return dict(proved=False, reason="singular Jacobian")
    del A0
    if not np.all(np.isfinite(C)):
        return dict(proved=False, reason="singular Jacobian")
    # rounding errors of C A alone are about gamma(M) |C| |A|; if that is not small the test cannot succeed
    cond = float(np.max(abs_matvec(C, rows_a0)))
    if not np.isfinite(cond) or gamma(M) * cond > 0.25:
        return dict(proved=False, reason="Jacobian too ill-conditioned in this basis (cond ~ %.1e)" % cond, cond=cond)
    # enclosure of C F (as mm(C, Fm) plus the radius of F)
    CGm = C @ Fm
    CGr = up(gamma(M) * up(abs_matvec(C, np.abs(Fm)) * (1.0 + gamma(M + 2)) + M * TINY) + M * TINY)
    CGr = up(CGr + up(abs_matvec(C, Fr) * (1 + gamma(M + 2)) + M * TINY))
    # size of the Newton step including its enclosure error; the box must be larger than that
    delta = float(np.max(np.abs(CGm) + CGr))
    # with a double-word centre u0 + u_lo the box around it lies in u0 +- (|u_lo| + ru); on the simplex the
    # Jacobian is enclosed around the exact centre (jacobian(dw_centre=True)), elsewhere over u0 +- (|u_lo| + ru)
    lo_abs = np.zeros(q) if par.u_lo is None else up(np.abs(par.u_lo))
    dwj = par.u_lo is not None and par.dom not in LEGENDRE
    last = None
    for f in tries:
        r = max(f * delta, 1e-300)
        rz = np.full(M, r)
        ru = np.zeros(q)
        ru[sel] = vs * rz
        if dwj:
            Jm, Jr = jacobian(par, n, u0, ru, dw_centre=True)
        ru = up(ru + lo_abs)
        if not dwj:
            Jm, Jr = jacobian(par, n, u0, ru)
        Am = Jm[:, sel]
        del Jm
        Am *= vs
        Ar = Jr[:, sel]
        del Jr
        Ar *= vs
        # The test needs row = (|I - C Am| + rad) rz, where rad bounds the rounding error of the product C Am
        # (gamma(M) |C| |Am|) and the width of the Jacobian (|C| Ar). Only the first term needs the matrix
        # product; the two radius terms are |C| (|Am| rz) and |C| (Ar rz), i.e. matrix-vector products.
        g = 1.0 + gamma(M + 2)
        va = up(abs_matvec(Am, rz) * g + M * TINY)
        vr = up((Ar @ rz) * g + M * TINY)
        del Ar
        row = np.empty(M)
        widths = np.empty(M)
        for s in range(0, M, ROW_BLOCK):
            e = min(s + ROW_BLOCK, M)
            Cb = C[s:e]
            aCb = np.abs(Cb)
            # |I - C Am|, midpoint only
            Bm = Cb @ Am
            np.negative(Bm, out=Bm)
            Bm[np.arange(e - s), np.arange(s, e)] += 1.0
            np.abs(Bm, out=Bm)
            b = up((Bm @ rz) * g + M * TINY)
            # rounding of the subtraction I - C Am (2 U |Bm| per entry)
            sub = up(b * 4 * U + M * TINY)
            # rounding of the product C Am
            prod = up(gamma(M) * up((aCb @ va) * g + M * TINY) + M * M * TINY)
            # width of the Jacobian over the box
            wid = up((aCb @ vr) * g + M * TINY)
            row[s:e] = up(up(up(b + sub) + prod) + wid)
            widths[s:e] = wid
            del Bm, aCb
        del Am
        K = up(up(np.abs(CGm) + CGr) + row)
        last = float(np.max(K) / r)
        if np.all(K < r):
            return dict(proved=True, r=r, ru=ru, kratio=last)
        # The width term alone already reaches r in some row. It is |C| (Ar rz) with rz = r, and the radius Ar
        # of the Jacobian enclosure does not shrink when the box grows (the Taylor forms have nonnegative
        # coefficients in the box radii), so wid / r does not shrink either: every larger box fails as well.
        if np.any(widths >= r):
            return dict(proved=False, reason="Krawczyk test not satisfied (max |K|/r = %.3g, Jacobian width over the box too large)" % last,
                        kratio=last, width_bound=True)
    return dict(proved=False, reason="Krawczyk test not satisfied (max |K|/r = %.3g)" % last, kratio=last)


def quality_over_box(par, u0, ru):
    """Rigorous weight signs of all rules in the box u0 +- ru: (all weights positive, some weight negative).

    Where the nodes lie (inside or outside the domain) is not part of the proof; it is checked numerically
    on the stored nodes (stored_check, INSIDE_TOL)."""
    w0, wr, c0, cr = par.points(u0, ru)
    pos = bool(np.all(dn(w0 - wr) > 0))
    w_hi = np.where(wr > 0, up(w0 + wr), w0)
    neg = bool(np.any(w_hi < 0))
    return pos, neg


# ---------------------------------------------------------------- part 1: stored numbers


def stored_check(dom, n, Xq, Wq):
    """Exact node/weight checks and a rigorous residual bound for the stored decimal numbers."""
    d = DIM[dom]
    if dom == "pyramid":
        marg = min(pyramid.margin(*p) for p in Xq)
    elif dom == "prism":
        marg = min(min(p[0], p[1], 1 - p[0] - p[1], 1 - abs(p[2])) for p in Xq)
    elif dom in LEGENDRE:
        marg = min(1 - abs(v) for p in Xq for v in p)
    else:
        marg = min(min(min(p), 1 - sum(p)) for p in Xq)
    minw = min(Wq)
    X = np.array([[float(v) for v in p] for p in Xq])
    W = np.array([float(v) for v in Wq])
    Xr = np.array([[float(up(frac_hi(abs(Fraction(float(v)) - v)))) for v in p] for p in Xq])
    Wr = np.array([float(up(frac_hi(abs(Fraction(float(v)) - v)))) for v in Wq])
    u = []
    ru = []
    widx = []
    cidx = []
    for p in range(len(W)):
        widx.append(len(u))
        u.append(W[p])
        ru.append(Wr[p])
        ci = []
        for c in range(d):
            ci.append(len(u))
            u.append(X[p][c])
            ru.append(Xr[p][c])
        cidx.append(ci)
    par = Param(dom, "stored", u, widx, cidx, np.ones((len(W), d)), np.zeros((len(W), d)), full_indices(d, n))
    exact = exact_integrals(dom, par.idx)
    fm, fr = residual(par, n, par.u0, np.array(ru), exact)
    bound = float(up(np.max(up(np.abs(fm) + fr)) / float(VOL[dom])))
    q = ("P" if minw > 0 else "N") + ("I" if marg >= 0 else "O")
    return dict(res_bound=bound, res_ok=bool(bound <= RES_TOL), margin_exact=float(marg), minw_exact=float(minw), quality_exact=q)


# ---------------------------------------------------------------- driver


def prove(dom, n, X, W, Xq, zero_tol, *, pyramid_basis=False, equal_pyramid=False):
    """Existence proof: symmetry-reduced if the rule has symmetries, otherwise in all unknowns."""
    global JOBS
    cands = []
    if equal_pyramid:
        assert dom == "pyramid" and pyramid_basis and len(set(W)) == 1
        sp = (equal_pyramid_param(n, X, W), 0.0, 1)
    elif dom == "prism":
        sp = None      # no symmetry reduction on the prism: all weights and coordinates are unknowns
    elif dom in LEGENDRE:
        sp = sym_param(dom, n, X, W, zero_tol=zero_tol)
    else:
        sp = simplex_sym_param(dom, n, X, W, Xq, zero_tol=zero_tol)
    if sp is not None:
        cands.append(sp)
    else:
        fp = full_param(dom, n, X, W, Xq, zero_tol)
        w0, wr, c0, cr = fp.points(fp.u0, np.zeros(len(fp.u0)))
        dev = float(up(np.max(np.abs(c0 - np.array(X))) * (1 + 1e-6) + 1e-300))
        cands.append((fp, dev, 1))
    res = None
    tried = []
    for par, dev, gsize in cands:
        if pyramid_basis:
            assert dom == "pyramid"
            par.pyramid_basis = True
        mode = par.mode if gsize == 1 else "sym%d" % gsize
        q = len(par.u0)
        M = len(par.idx) + len(par.cons)
        if q < M:
            res = dict(proved=False, mode=mode, equations=M, unknowns=q, reason="more equations (%d) than unknowns (%d)" % (M, q))
            tried.append(res)
            continue
        if q * M > MAX_SYSTEM:
            res = dict(proved=False, mode=mode, equations=M, unknowns=q, reason="system too large (%d x %d)" % (M, q))
            tried.append(res)
            continue
        exact = pyramid_basis_integrals(par.idx) if pyramid_basis else exact_integrals(dom, par.idx)
        initial_centre = par.u0
        pairs = len(par.idx) * len(par.const)
        if dom == "tetra" and gsize > 1 and pairs > EXACT_PAIRS and TETRA_CACHE_MIB > 0:
            try:
                par.tetra_centre = _TetraCentre(n, par.idx, len(par.const))
            except (MemoryError, OSError):
                pass  # The bounded block path needs no shared storage.
        shift = refine(par, n, exact)
        # the retry with exact sums is only needed if the first pass used the interval residual
        retry = (dom in LEGENDRE and gsize > 1 and not par.cons and EXACT_PAIRS < pairs <= BOX_EXACT_RETRY_PAIRS
                 and not dw_applies(par))
        # With the exact retry available, the first pass tries only the first box size: every proof so far
        # succeeded there, and each further size costs a Jacobian enclosure over the box.
        # On the simplex a failed pass is followed by the pass around a double-word centre below, which takes the
        # Jacobian at the centre as preconditioner; the repetition with that Jacobian around the float centre is
        # then only needed if the double-word pass fails as well.
        dw_next = simplex_dw_retry_jobs(par, n) > 0
        if retry:
            k = krawczyk(par, n, exact, tries=(1.5,), rerun=False)
        else:
            k = krawczyk(par, n, exact, rerun=not dw_next)
        if retry and not k["proved"] and "kratio" in k:
            # Retry the same enclosure test with exact residuals during refinement and at the centre.
            # The refinement goes on from the centre of the first pass (that saves exact residuals, which
            # dominate the run time here); the shift is measured from the initial centre.
            par.exact_pair_limit = BOX_EXACT_RETRY_PAIRS
            par.force_exact = True
            refine(par, n, exact)
            shift = float(up(np.max(np.abs(par.u0 - initial_centre)) * (1 + 1e-6) + 1e-300))
            k = krawczyk(par, n, exact)
        # Check available RAM again after the float pass, before allocating
        # the stronger retry. Other concurrent processes can reduce the budget.
        dw_jobs = simplex_dw_retry_jobs(par, n) if dw_next and not k["proved"] and "kratio" in k else 0
        if (not k["proved"] and "kratio" in k and dom in ("triangle", "tetra") and
                par.mode != "stored" and not dw_jobs):
            blocked = ("explicit VR_SIMPLEX_DW_PAIRS budget" if
                       SIMPLEX_DW_PAIRS is not None and pairs > SIMPLEX_DW_PAIRS else
                       "available-memory budget")
            k["reason"] += "; exact double-word retry skipped by " + blocked
        if dw_jobs:
            # retry around a double-word centre (refine_low); the proven rule then lies within |u_lo| + r of u0
            float_centre = (par.u0, par.u_lo, par.centre_enc, shift)
            par.exact_pair_limit = pairs
            old_jobs = JOBS
            try:
                JOBS = dw_jobs
                shift = float(up(shift + refine_low(par, n)))
                k = krawczyk(par, n, exact)
            finally:
                JOBS = old_jobs
            if k["proved"]:
                mode = mode + "+dw-centre"
            else:
                # the repetition of the first pass with the Jacobian at the float centre as preconditioner
                par.u0, par.u_lo, par.centre_enc, shift = float_centre
                par.exact_pair_limit = None
                par.j_pre = None
                k = krawczyk(par, n, exact)
        if (not k["proved"] and "kratio" in k and dom in LEGENDRE and not par.cons and par.mode != "stored"
                and pairs <= BOX_EXACT_RETRY_PAIRS):
            # Last resort on square and cube: the same test around a double-word centre (refine_low_box), for rules
            # whose orbit almost lies on an axis. It runs only after the normal test failed, so no other proof changes.
            float_centre = (par.u0, par.u_lo, par.centre_enc, shift, par.j_pre)
            par.exact_pair_limit = BOX_EXACT_RETRY_PAIRS
            shift = float(up(shift + refine_low_box(par, n, exact)))
            k2 = krawczyk(par, n, exact)
            if k2["proved"]:
                k = k2
                mode = mode + "+dw-centre"
            else:
                par.u0, par.u_lo, par.centre_enc, shift, par.j_pre = float_centre
        k["mode"] = mode
        k["equations"] = M
        k["unknowns"] = q
        if k["proved"]:
            pos, neg = quality_over_box(par, par.u0, k["ru"])
            k["dist"] = float(up(float(np.max(k["ru"])) + dev + shift))
            k["pos"] = pos
            k["neg"] = neg
            k["weights_proved"] = "P" if pos else ("N" if neg else "?")
            del k["ru"]
            res = k
            break
        res = k
        tried.append(k)
    return res


def newton_cotes_proof(n, Xq, Wq):
    """Enclose the stored Legendre residual and exhibit an exact rational rule on the fixed grid."""
    from newton_cotes import weights

    m = len(Wq) - 1
    if m < 1 or n != (1 if m == 1 else m + 1) or len(Xq) != m + 1:
        raise ValueError("Unexpected closed Newton-Cotes degree or point count")
    half = list(weights(m))
    witness = half + half[:(m + 1) // 2][::-1]
    # Check the witness independently of its construction. Clear denominators in
    # every moment equation, including the extra degree for odd point counts.
    den = math.lcm(*(w.denominator for w in witness))
    terms = [int(w * den) for w in witness]
    grid = list(range(-m, m + 1, 2))
    for k in range(n + 1):
        if (k + 1) * sum(terms) != (0 if k % 2 else 2 * den * m**k):
            raise ArithmeticError("Invalid rational Newton-Cotes witness")
        terms = [t * a for t, a in zip(terms, grid)]

    # On [-1,1], |P_k| <= 1 and Markov's inequality gives |P'_k| <= k^2.
    # Enclose each stored term about the exact term, accumulating radii
    # as fractions. Only the final upper bounds are rounded outwards.
    radius = Fraction(0)
    distance = Fraction(0)
    margin = min(1 - abs(x) for x, in Xq)
    for (x,), w, a, v in zip(Xq, Wq, grid, witness):
        dx = abs(x - Fraction(a, m))
        dw = abs(w - v)
        radius += dw + abs(v) * n*n * dx
        distance = max(distance, dx, dw)
    bound = frac_hi(radius / 2) if margin >= 0 else math.inf
    minimum = min(Wq)
    quality = ("P" if minimum > 0 else "N") + ("I" if margin >= 0 else "O")
    stored = dict(res_bound=bound, res_ok=bound <= RES_TOL, margin_exact=float(margin),
                  minw_exact=float(minimum), quality_exact=quality)
    positive = min(witness) > 0
    negative = min(witness) < 0
    exact_quality = "PI" if positive else ("NI" if negative else "?I")
    if distance > Fraction(1, 10**48) or quality != exact_quality:
        return stored, dict(proved=False, mode="rational-grid", reason="stored rule differs from fixed grid witness")
    return stored, dict(proved=True, mode="rational-grid", dist=frac_hi(distance),
                        pos=positive, neg=negative, quality_proved=exact_quality)


def rational_witness(dom, n, Xq, Wq):
    """Bounded exact rational reconstruction for degenerate low-degree rules.

    Rational guesses are accepted only after checking every monomial over
    the physical reference domain in exact arithmetic. No rank or numerical
    residual condition is used as a substitute for polynomial exactness.
    """
    if dom not in ("interval", "square", "cube", "triangle", "tetra") or n > 12 or len(Wq) > 128:
        return None
    d = DIM[dom]
    X = [tuple(v.limit_denominator(10**6) for v in p) for p in Xq]
    W = [v.limit_denominator(10**6) for v in Wq]
    distance = max([abs(u-v) for p,q in zip(Xq,X) for u,v in zip(p,q)] +
                   [abs(u-v) for u,v in zip(Wq,W)])
    if distance > Fraction(1,10**12) or len(set(X)) != len(X) or 0 in W:
        return None
    for a in full_indices(d,n):
        if dom in ("triangle","tetra"):
            target = Fraction(math.prod(math.factorial(k) for k in a),
                              math.factorial(sum(a)+d))
        else:
            target = math.prod(Fraction(0) if k % 2 else Fraction(2,k+1) for k in a)
        if sum(w*math.prod(v**k for v,k in zip(p,a)) for p,w in zip(X,W)) != target:
            return None
    pos = min(W)>0
    neg = min(W)<0
    return dict(proved=True, mode="exact-rational-witness", dist=frac_hi(distance),
                pos=pos, neg=neg, weights_proved="P" if pos else "N")


def set_quality_proved(ex, stored):
    """Quality of a proven rule: the weight signs come from the interval proof, the location of the nodes from
    the numerical check of the stored nodes (exact rational margin, tolerance INSIDE_TOL). The proof does not
    show where the nodes of the nearby exact rule lie; a node on the boundary or a few ulp outside is no failure."""
    if ex.get("proved"):
        ex["quality_proved"] = ex["weights_proved"] + ("I" if stored["margin_exact"] >= -INSIDE_TOL else "O")


def disk_witness(path, rule):
    """Load a proof centre within the rule tree, never its cached proof."""
    rel = rule.get("proof_witness")
    if not isinstance(rel, str) or not rel.startswith("rules/") or not rel.endswith(".json"):
        raise ValueError("disk proof_witness must name a rule JSON file")
    rules = os.path.realpath(os.path.join(ROOT, "rules"))
    witness_path = os.path.realpath(os.path.join(ROOT, rel))
    if (os.path.commonpath([rules, witness_path]) != rules
            or witness_path == os.path.realpath(path)):
        raise ValueError("invalid disk witness path")
    with open(witness_path, encoding="utf8") as fh:
        witness = unpack_rule(json.load(fh, parse_float=Fraction))
    for key in ("domain", "dimension", "degree", "points", "quality"):
        if witness.get(key) != rule.get(key):
            raise ValueError("disk witness disagrees on " + key)
    if rule.get("quality") != "PI":
        raise ValueError("nearby disk witness currently requires PI")
    return ([[Fraction(v) for v in p] for p in witness["nodes"]],
            [Fraction(v) for v in witness["weights"]])


class _ProofNumber(str):
    """A JSON number token, distinct from a string containing a number."""


def exact_ball_proof_key(raw):
    """Full exact proof input, not the truncated sidecar content hash.

    Ball proof dispatch takes only (degree, Xq, Wq); orbit and weight
    constraints are derived from those arguments, not from family labels.
    Other domains can have family- or file-dependent proof dispatch and
    deliberately do not use this cache.
    """
    r = json.loads(raw, parse_int=_ProofNumber, parse_float=_ProofNumber)
    if r.get("domain") != "ball" or "proof_witness" in r:
        return None
    if type(r.get("degree")) is not _ProofNumber or r.get("quality") not in ("PI", "PO", "NI", "NO"):
        return None
    dim = r.get("dimension")
    if dim is not None and type(dim) is not _ProofNumber:
        return None
    rows = r["nodes"]
    if not rows or any(len(row) != 4 or any(type(value) is not _ProofNumber for value in row) for row in rows):
        return None
    # Keep the entire canonical ordered tuple data and exact decimal spellings.
    # Python's bytes-key equality compares the whole key, even on a collision.
    core = [r["domain"], r["degree"], r["quality"], dim, rows]
    return json.dumps(core, separators=(",", ":"), ensure_ascii=True).encode("ascii")


class BallProofCache:
    """Bounded, in-process cache of successful proofs, never read from disk."""

    def __init__(self, max_key_bytes=32 * 1024 * 1024):
        self.entries = OrderedDict()
        self.key_bytes = 0
        self.max_key_bytes = max_key_bytes

    def lookup(self, key):
        if key is None or key not in self.entries:
            return None
        self.entries.move_to_end(key)
        return deepcopy(self.entries[key])

    def remember(self, key, res):
        if key is None or len(key) > self.max_key_bytes or verdict(res) != (True, True):
            return
        if key in self.entries:
            self.entries.move_to_end(key)
            return
        while self.key_bytes + len(key) > self.max_key_bytes:
            old, _ = self.entries.popitem(last=False)
            self.key_bytes -= len(old)
        self.entries[key] = deepcopy((res["id"], res["stored"], res["exist"]))
        self.key_bytes += len(key)


def check_rule(path, proof_cache=None):
    with open(path, "rb") as fh:
        raw = fh.read()
    r = unpack_rule(json.loads(raw.decode("utf8"), parse_float=Fraction))
    dom = r["domain"]
    n = int(r["degree"])
    Xq = [[Fraction(v) for v in p] for p in r["nodes"]]
    Wq = [Fraction(v) for v in r["weights"]]
    t0 = time.time()
    out = dict(id=r["id"], file=os.path.relpath(path, ROOT).replace(os.sep, "/"), domain=dom, degree=n, points=len(Wq), quality=r.get("quality"), status=r.get("status"), sha=content_sha(raw.decode("utf8")))
    if "projective_sphere_witness" in r:
        if dom != "sphere3":
            raise ValueError("projective_sphere_witness is only valid on sphere3")
        import verify_4d
        out["stored"], out["exist"] = verify_4d.radial_check(
            dom, n, Xq, Wq, projective_witness=r["projective_sphere_witness"])
        out["seconds"] = round(time.time() - t0, 2)
        return out
    if dom == "sphere":
        # the unit sphere has its own proof (tools/verify_sphere.py): exact integer evaluation of the spherical harmonics
        import verify_sphere
        verify_sphere.bind(sys.modules[__name__])
        out["stored"], out["exist"] = verify_sphere.check(n, Xq, Wq)
        out["seconds"] = round(time.time() - t0, 2)
        return out
    if dom == "ball":
        # spherical product rules of the unit ball have their own proof (tools/ball_proof.py)
        import ball_proof
        key = exact_ball_proof_key(raw) if proof_cache is not None else None
        cached = proof_cache.lookup(key) if proof_cache is not None else None
        if cached is None:
            out["stored"], out["exist"] = ball_proof.check(n, Xq, Wq)
            if proof_cache is not None:
                proof_cache.remember(key, out)
        else:
            out["proof_reused_from"], out["stored"], out["exist"] = cached
        out["seconds"] = round(time.time() - t0, 2)
        return out
    if dom == "shell":
        # spherical product rules of the spherical shell have their own proof (tools/shell_proof.py)
        import shell_proof
        out["stored"], out["exist"] = shell_proof.check(n, Xq, Wq)
        if not out["exist"].get("proved"):
            import orbit_domain_proof      # any rule invariant under a finite group of the domain
            stored, exist = orbit_domain_proof.check("shell", n, Xq, Wq)
            if exist["proved"]:
                out["stored"], out["exist"] = stored, exist
        out["seconds"] = round(time.time() - t0, 2)
        return out
    if dom in ("cylinder", "cone"):
        # rules on the circular cylinder and the cone have their own proof (tools/volume_proof.py)
        import volume_proof
        out["stored"], out["exist"] = volume_proof.check(dom, n, Xq, Wq)
        out["seconds"] = round(time.time() - t0, 2)
        return out
    if dom == "torus":
        import torus_ambient_proof
        if torus_ambient_proof.exterior_stored(Xq):
            out["stored"], out["exist"] = torus_ambient_proof.check(n, Xq, Wq)
            out["seconds"] = round(time.time() - t0, 2)
            return out
        # rules on the torus surface have their own proof (tools/torus_proof.py)
        import torus_proof
        import orbit_domain_proof          # any rule invariant under a finite group of the domain
        orbit_first = len(Wq) > 400        # the proof on all nodes is far too slow for large rules
        if orbit_first:
            out["stored"], out["exist"] = orbit_domain_proof.check("torus", n, Xq, Wq)
        if not (orbit_first and out["exist"].get("proved")):
            out["stored"], out["exist"] = torus_proof.check(n, Xq, Wq)
        if not (orbit_first or out["exist"].get("proved")):
            stored, exist = orbit_domain_proof.check("torus", n, Xq, Wq)
            if exist["proved"]:
                out["stored"], out["exist"] = stored, exist
        out["seconds"] = round(time.time() - t0, 2)
        return out
    if dom in ("line_gauss", "plane_gauss", "space_gauss", "hyperspace_gauss"):
        # R^d with the weight exp(-|x|^2) has its own proof (tools/gauss_weight_proof.py)
        import gauss_weight_proof
        kwargs = ({"sign_orbit_witness": r["gaussian_sign_orbit_witness"]}
                  if "gaussian_sign_orbit_witness" in r else {})
        out["stored"], out["exist"] = gauss_weight_proof.check(dom, n, Xq, Wq, **kwargs)
        out["seconds"] = round(time.time() - t0, 2)
        return out
    if dom == "disk":
        # the unit disk has its own proof (tools/verify_disk.py): exact integer evaluation of the Zernike functions
        import verify_disk
        verify_disk.bind(sys.modules[__name__])
        if "proof_witness" in r:
            witness_Xq, witness_Wq = disk_witness(path, r)
            out["stored"], out["exist"] = verify_disk.check_nearby(n, Xq, Wq, witness_Xq, witness_Wq)
        else:
            out["stored"], out["exist"] = verify_disk.check(n, Xq, Wq)
        out["seconds"] = round(time.time() - t0, 2)
        return out
    if dom in ("tesseract", "pentatope", "hyperball", "sphere3"):
        # fully symmetric rules on the 4D domains have their own proof (tools/verify_4d.py)
        import verify_4d
        out["stored"], out["exist"] = verify_4d.check(dom, n, Xq, Wq)
        out["seconds"] = round(time.time() - t0, 2)
        return out
    if r.get("family") == "newton_cotes" and dom == "interval":
        out["stored"], out["exist"] = newton_cotes_proof(n, Xq, Wq)
        out["seconds"] = round(time.time() - t0, 2)
        return out
    out["stored"] = stored_check(dom, n, Xq, Wq)
    X = [[float(v) for v in p] for p in Xq]
    W = [float(v) for v in Wq]
    q = r.get("quality") or ""

    if dom == "prism" and r.get("family") == "equal_weights" and r.get("symmetry") == "full":
        # A complete D3h decomposition and fixed equal weights avoid the huge
        # unrestricted Jacobian. The specialized proof validates both itself.
        import prism_equal_sym_proof
        alt = prism_equal_sym_proof.prove(n, Xq, Wq)
        set_quality_proved(alt, out["stored"])
        out["exist"] = alt
        if verdict(out) == (True, True):
            out["seconds"] = round(time.time() - t0, 2)
            return out

    if dom == "prism" and q in ("PI", "PO", "NI", "NO") and r.get("symmetry") == "full" and r.get("family") != "equal_weights":
        # Full D3h prism rules with free orbit masses have a much
        # smaller invariant system. Reconstruct the exact orbits and prove
        # all invariant equations (including the constant) before trying
        # the unchanged unrestricted proof.
        import prism_equal_sym_proof
        alt = prism_equal_sym_proof.prove(n, Xq, Wq, variable_weights=True)
        set_quality_proved(alt, out["stored"])
        out["exist"] = alt
        if verdict(out) == (True, True):
            out["seconds"] = round(time.time() - t0, 2)
            return out

    if dom == "pyramid" and r.get("family") == "equal_weights" and len(set(Wq)) == 1:
        # Use the orthogonal pyramid moments and fix the equal-weight
        # constraint algebraically rather than refine thousands of weights
        # independently. If it cannot certify, the old route remains intact.
        try:
            alt = prove(dom, n, X, W, Xq, 0.0, pyramid_basis=True, equal_pyramid=True)
            set_quality_proved(alt, out["stored"])
            out["exist"] = alt
            if verdict(out) == (True, True):
                alt["basis"] = "pyramid-jacobi"
                alt["equal_weights_proved"] = True
                out["seconds"] = round(time.time() - t0, 2)
                return out
        finally:
            _pyramid_factor_centre.cache_clear()

    prism_full_fits = True
    generic_fits = True
    if dom == "prism":
        import prism_proof
        generic_fits = prism_proof.full_system_fits(n,len(Wq),exact_product=False)
        prism_full_fits = prism_proof.full_system_fits(n,len(Wq))
    if generic_fits:
        res = prove(dom, n, X, W, Xq, 0.0)
    else:
        # Keep the actual reduced-proof failure, rather than allocate the
        # much larger unreduced Jacobian. This does not certify anything;
        # the failed rule still fails strict verification.
        res = out.get("exist") or dict(proved=False, mode="prism", reason="unrestricted prism system exceeds available workspace")
        res["unrestricted_fallback"] = "unrestricted prism system exceeds available workspace"
    if dom in ("square", "cube") and not res.get("proved"):
        # exact tensor products of one 1D rule: the 1D interval proof replaces the large product system
        import tensor_proof
        alt = tensor_proof.prove(dom, n, X, W, Xq, prove)
        if alt is not None and alt.get("proved"):
            res = alt
    set_quality_proved(res, out["stored"])
    out["exist"] = res
    if verdict(out) == (True, False) and r.get("origin") == "literature":
        # Degenerate exact boundary rules can have fewer free parameters than
        # invariant equations. Check a bounded rational witness instead.
        exact = rational_witness(dom, n, Xq, Wq)
        if exact is not None:
            set_quality_proved(exact, out["stored"])
            out["exist"] = exact
            if verdict(out) == (True, True):
                out["seconds"] = round(time.time() - t0, 2)
                return out
            out["exist"] = res
    if dom == "pyramid" and verdict(out) == (True, False):
        # A tensor Legendre Jacobian on the enclosing box becomes ill-conditioned
        # at higher degrees. Retry existence alone in a basis orthogonal under
        # the pyramid measure, keeping the original result if no strict gain.
        try:
            alt = prove(dom, n, X, W, Xq, 0.0, pyramid_basis=True)
            set_quality_proved(alt, out["stored"])
            if alt.get("proved"):
                out["exist"] = alt
                if verdict(out) == (True, True):
                    alt["basis"] = "pyramid-jacobi"
                else:
                    out["exist"] = res
        finally:
            _pyramid_factor_centre.cache_clear()
    if dom == "prism" and prism_full_fits and verdict(out) == (True, False):
        # The Legendre products on the prism are too ill-conditioned from degree 13 on; retry in the orthogonal basis.
        import prism_proof
        alt = prism_proof.check(n, Xq, Wq, stored=out["stored"])[1]
        set_quality_proved(alt, out["stored"])
        if alt.get("proved"):
            out["exist"] = alt
    out["seconds"] = round(time.time() - t0, 2)
    return out


def changed_files(base):
    out = subprocess.run(["git", "diff", "--name-only", "--no-renames", "--diff-filter=AM", base, "--", "rules"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [os.path.join(ROOT, f) for f in out.split() if f.endswith(".json") and not f.endswith("family.json")]


def verdict(res):
    """Part 1 passes if the residual bound holds and the exact quality agrees; part 2 if the stored quality is proven."""
    st = res["stored"]
    q = res["quality"] or ""
    ok1 = st["res_ok"] and (
        st["quality_exact"] == q
        or (len(q) == 2 and q[1] == "I" and st["quality_exact"] == q[0] + "O" and st["margin_exact"] >= -INSIDE_TOL)
    )
    ex = res["exist"]
    ok2 = (
        bool(ex.get("proved"))
        and (q[:1] != "P" or ex.get("pos"))
        and (q[:1] != "N" or ex.get("neg"))
        and (q[1:] != "I" or st["margin_exact"] >= -INSIDE_TOL)
        and (q[1:] != "O" or st["margin_exact"] < -INSIDE_TOL)
    )
    return ok1, ok2


def proof_path(rule_path):
    """The proof of a rule is stored next to it: same name, extension .proof instead of .json."""
    return os.path.splitext(rule_path)[0] + ".proof"


def load_proof(rule_path):
    """The stored proof entry of a rule file, or None."""
    p = proof_path(rule_path)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf8") as fh:
        return json.load(fh)


def save_proof(res):
    """Write the result of one rule next to the rule file."""
    p = proof_path(os.path.join(ROOT, res["file"]))
    with open(p, "w", encoding="utf8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")


def all_rule_files():
    from rule_paths import rule_files
    return sorted(map(str, rule_files(os.path.join(ROOT, "rules"))))


def missing_files():
    """Rule files whose numbers have no successful proof next to them."""
    out = []
    for f in all_rule_files():
        with open(f, encoding="utf8") as fh:
            text = fh.read()
        e = load_proof(f)
        if not (e and e.get("sha") == content_sha(text) and e.get("ok_stored") and e.get("ok_exist")
                and e.get("exist", {}).get("quality_proved") == e.get("quality")):
            out.append(f)
    return out


def write_report(path, results):
    """Combined report of one run (for workflow artifacts); the proofs of record are the .proof files."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(dict(tool="tools/verify_rigorous.py", rules=results), fh, indent=1)
        fh.write("\n")


def report_key(results):
    """What a report says, without run times and rounding noise: per rule file hash and verdicts."""
    out = []
    for r in results:
        ex = r.get("exist", {})
        out.append((r.get("id"), r.get("sha"), r.get("ok_stored"), r.get("ok_exist"), ex.get("quality_proved"), ex.get("mode")))
    return sorted(out, key=lambda t: str(t))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", help="rule files (default: all)")
    ap.add_argument("--changed", help="only rule files added or changed against this git revision")
    ap.add_argument("--report", help="write the results as JSON to this file")
    ap.add_argument("--strict", action="store_true", help="also fail if the existence proof does not succeed")
    ap.add_argument("--save", action="store_true", help="write the result of every checked rule to its proof file, next to the rule file (same name, extension .proof)")
    ap.add_argument("--missing", action="store_true", help="only rule files without a successful proof of exactly their numbers next to them")
    ap.add_argument("--read-only-literature", action="store_true", help="verify literature rules without writing proof files")
    ap.add_argument("--update", action="store_true", help="like --save, but only for rules whose result changed (a different file hash or verdict); run times and last digits of distances do not count")
    ap.add_argument("--fail-fast", action="store_true", help="stop at the first rule that fails (stored numbers bad, or with --strict not proven); rules are checked in order of increasing number of nodes")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes for exact sums, factor tables and tetrahedral enclosures; 0 = all cores")
    ap.add_argument("--shard", help="I/N: check only every N-th rule file (after sorting by size), starting with number I (0 <= I < N), so that a full run can be split over several jobs")
    ap.add_argument("--summary", help="append a Markdown summary to this file (e.g. $GITHUB_STEP_SUMMARY)")
    args = ap.parse_args()
    global JOBS
    JOBS = args.jobs if args.jobs > 0 else (os.cpu_count() or 1)
    if args.files:
        files = [os.path.abspath(f) for f in args.files]
    elif args.changed:
        files = changed_files(args.changed)
    elif args.missing:
        files = missing_files()
    else:
        files = all_rule_files()
    files = smallest_first(files)
    if args.shard:
        i, n_shards = (int(t) for t in args.shard.split("/"))
        if not 0 <= i < n_shards:
            ap.error("--shard I/N needs 0 <= I < N")
        files = files[i::n_shards]
    results = []
    bad1 = 0
    bad2 = 0
    hard2 = 0
    if not files:
        print("no rule files to check")
    proof_cache = BallProofCache()
    for f in files:
        res = check_rule(f, proof_cache)
        ok1, ok2 = verdict(res)
        res["ok_stored"] = ok1
        res["ok_exist"] = ok2
        bad1 += not ok1
        bad2 += not ok2
        hard2 += not ok2
        ex = res["exist"]
        if ex.get("proved"):
            info = "%s exact rule within %.1e, proven %s" % (ex["mode"], ex["dist"], ex["quality_proved"])
        else:
            info = "%s not proven: %s" % (ex.get("mode", "-"), ex.get("reason"))
        if res.get("proof_reused_from"):
            info += " [identical input proved earlier this run: %s]" % res["proof_reused_from"]
        print("%-34s %s %s  residual <= %.1e  %s  (%.1fs)" % (res["id"], "ok " if ok1 else "BAD", "ok " if ok2 else "-- ", res["stored"]["res_bound"], info, res["seconds"]), flush=True)
        results.append(res)
        if args.fail_fast and (not ok1 or (args.strict and not ok2)):
            print("fail fast: stopping after %d of %d rules" % (len(results), len(files)), flush=True)
            break
    print("checked %d rules: stored numbers %d ok, %d bad; existence proven %d, not proven %d" % (len(results), len(results) - bad1, bad1, len(results) - bad2, bad2))
    if args.report:
        write_report(args.report, results)
    if args.save or args.update:
        written = 0
        for res in results:
            if args.read_only_literature:
                from prepare_pr_rules import family_role
                if family_role(os.path.join(ROOT, res["file"])) == "literature":
                    continue
            if args.update:
                old = load_proof(os.path.join(ROOT, res["file"]))
                if old is not None and report_key([old]) == report_key([res]):
                    continue
            save_proof(res)
            written += 1
        print("%d proof files written next to the rule files" % written)
    if args.summary:
        with open(args.summary, "a") as fh:
            fh.write("### Interval proofs (tools/verify_rigorous.py)\n\n")
            fh.write("%d rules: stored numbers %d ok, %d bad; existence of an exact rule proven for %d, not proven for %d.\n\n" % (len(results), len(results) - bad1, bad1, len(results) - bad2, bad2))
            fh.write("| rule | stored numbers | existence | detail |\n|---|---|---|---|\n")
            for res in results:
                ex = res["exist"]
                det = ("%s, within %.1e, %s" % (ex["mode"], ex["dist"], ex["quality_proved"])) if ex.get("proved") else (ex.get("reason") or "")
                fh.write("| %s | %s | %s | %s |\n" % (res["id"], "ok" if res["ok_stored"] else "**bad**", "proven" if res["ok_exist"] else "not proven", det))
    if bad1 or (args.strict and hard2):
        sys.exit(1)


if __name__ == "__main__":
    main()
