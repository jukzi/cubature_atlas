"""Exact ambient degree-one singleton cubature on a unit sphere.

This rule deliberately uses an off-surface node. A spherical chart must not
project that node to the surface: it integrates ambient linear polynomials.
"""
from fractions import Fraction
import math


def upper_float(q):
    value = float(q)
    if Fraction(value) < q:
        value = math.nextafter(value, math.inf)
    return value


def check(Xq, Wq, area_lo, area_hi, margin, res_tol, inside_tol):
    """Check actual stored moments, then exhibit the unique exact singleton.

    Callers supply independently enclosed sphere area and the stored margin.
    Reflection symmetry gives zero integral for every linear coordinate.
    The witness is therefore exactly x=0, w=area, including its positive
    physical weight. The distance is the largest coordinate/weight error.
    """
    x, w = Xq[0], Wq[0]
    dim = len(x)
    assert dim in (3, 4) and len(Xq) == len(Wq) == 1
    assert 0 < area_lo <= area_hi
    mass_error = max(abs(w - area_lo), abs(w - area_hi))
    # Under the probability-normalized surface measure the coordinate basis
    # is sqrt(dim)*x_j. Bound also every unit orthogonal linear combination
    # (including the complex spherical harmonics) by sqrt(dim)*||w*x||/area
    # <= dim*max_j |w*x_j|/area. No surface projection is involved.
    linear_error = dim * max(abs(w * v) for v in x)
    res = upper_float(max(mass_error, linear_error) / area_lo)
    exterior = margin < -Fraction(inside_tol)
    quality = ("P" if w > 0 else "N") + ("O" if exterior else "I")
    stored = dict(res_bound=res, res_ok=res <= res_tol,
                  margin_exact=float(margin), minw_exact=float(w), quality_exact=quality)
    distance = max(mass_error, *(abs(v) for v in x))
    # Keep the exact-witness distance guard used by the rational witness
    # path. A poor rule must not pass merely because a centroid exists.
    if not stored["res_ok"] or quality != "PO" or distance > Fraction(1, 10**12):
        return stored, dict(proved=False, mode="sphere-ambient-centroid",
                            reason="stored singleton differs from the exact ambient centroid")
    witness = dict(nodes=[[0] * dim], weights=["4*pi" if dim == 3 else "2*pi^2"])
    return stored, dict(proved=True, mode="sphere-ambient-centroid", dist=upper_float(distance),
                        pos=True, neg=False, weights_proved="P", quality_proved="PO",
                        inside=False, outside=True, equations=dim+1, unknowns=dim+1,
                        witness=witness)
