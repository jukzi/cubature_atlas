"""Certified node-count bounds for exact positive cubature on S² and S³."""

from functools import lru_cache
from math import comb, isfinite


def dgs_bound(degree, ambient):
    """Classical spherical Fisher bound (Delsarte–Goethals–Seidel)."""
    k = degree // 2
    if degree % 2:
        return 2 * comb(k + ambient - 1, ambient - 1)
    return (comb(k + ambient - 1, ambient - 1)
            + (comb(k + ambient - 2, ambient - 1) if k else 0))


def _gegenbauer(degree, ambient, x):
    """Evaluate C_p^(ambient/2) exactly at a rational point."""
    a, b = 1, ambient * x
    if degree == 0:
        return a
    for j in range(2, degree + 1):
        a, b = b, ((2*j + ambient - 2)*x*b - (j + ambient - 2)*a) / j
    return b


def _root_lower(degree, ambient, fmpq):
    # SciPy merely proposes a rational bracket. An exact sign change
    # (or endpoint zero) proves the largest root is at least its lower
    # endpoint, regardless of which root this bracket actually contains.
    from scipy.special import roots_jacobi
    estimate = roots_jacobi(degree, (ambient-1)/2, (ambient-1)/2)[0][-1]
    if not isfinite(estimate):
        return None
    scale = 10**12
    center = int(estimate * scale)
    a, b = fmpq(center-3, scale), fmpq(center+4, scale)
    if not 0 <= a < b < 1:
        return None
    if _gegenbauer(degree, ambient, a) * _gegenbauer(degree, ambient, b) > 0:
        return None
    return a


@lru_cache(maxsize=402)
def _yudin(degree, ambient):
    """Yudin's bound on the reciprocal unit-sphere cap area.

    Theorem 2 of doi:10.1070/IM1997V061N03ABEH000132 is stated for
    equal-weight designs. Its nonnegative zonal kernel F gives the
    positive-weight extension: normalize sum(w)=1; the kernel energy
    is at least F(1)*sum(w²) since F and all w_i*w_j are nonnegative.
    Its harmonic expansion gives energy <= F_0: degrees 1..p vanish
    by exactness, higher coefficients are nonpositive and harmonic
    kernels are positive semidefinite. Cauchy implies N>=F(1)/F_0.
    This requires all points on the unit sphere and nonnegative weights.
    See docs/sphere.md for the cap formula. No floating-point ceil is
    used in the certificate.
    """
    base = dgs_bound(degree, ambient)
    if degree <= 1:
        return base
    try:
        # Keep dependencies lazy: plans for other domains incur no cost.
        from flint import fmpq, arb, ctx
        a = _root_lower(degree, ambient, fmpq)
        if a is None:
            return base
        if ambient == 3:
            # S²: exact rational inverse cap fraction.
            value = 2 / (1 - a)
            return max(base, -((-int(value.p)) // int(value.q)))
        # S³: cap fraction = (acos(a) - a sqrt(1-a²))/pi.
        with ctx.workprec(128):
            x = arb(a)
            value = arb.pi() / (x.acos() - x * (1 - x*x).sqrt())
            if not value.is_finite():
                return base
            floor = value.lower().floor().unique_fmpz()
            if floor is None:
                return base
            lower = int(floor)
            if value > lower:
                lower += 1
            return max(base, lower)
    except (ImportError, ArithmeticError, ValueError, RuntimeError):
        # Absence of optional certified arithmetic or an uncertified
        # root bracket must never exclude an admissible search.
        return base


def certified_bound(degree, ambient):
    """Safe bound for p>=0, ambient 3/4, using certified p<=200 cap bounds.

    Higher degrees inherit the degree-200 bound by exactness, and use
    their own DGS bound. This is a certification work limit, not a
    search-degree limit or an extrapolation.
    """
    if degree < 0 or ambient not in (3, 4):
        raise ValueError("expected nonnegative degree, ambient dimension 3 or 4")
    return max(dgs_bound(degree, ambient), _yudin(min(degree, 200), ambient))


def s3_polynomial_bound(degree):
    """Explicit rational nonnegative-polynomial certificates on S³.

    This is a finite list of *proved thresholds*, not a cap on searches:
    exactness of higher degree implies exactness at every lower degree.
    See docs/hypersphere.md and exact U-basis regression tests. Applicable
    only to positive normalized weights at unit S³ nodes.
    """
    return max((count for p,count in ((4, 15), (6, 32), (8, 59),
                                      (9, 73), (10, 97), (12, 149))
                if degree >= p), default=0)
