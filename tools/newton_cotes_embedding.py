"""Exact lower companions of odd-point closed Newton-Cotes formulas.

For m=N-1 even, x_i=2i/m-1 and c_i=(-1)^i binom(m,i). The mth finite
forward difference gives sum c_i p(x_i)=0 for deg(p)<m, and
sum c_i x_i^m = (2/m)^m m! != 0. Thus subtracting alpha*c from the exact
closed-grid rule (degree m+1) gives a genuine degree m-1 rule for every
nonzero alpha. All solutions at degree m-1 have this form, since the
(N-1)-by-N Vandermonde matrix has rank N-1. Choosing an alpha at one of
the rational ratios w_i/c_i with the maximum number of ties gives the
minimum lower node count on this exact fixed grid. Mirror pairs share
ratios, so at least two weights can be eliminated for signed upper rules.

All coordinates and weights of the *upper* formula remain unchanged.
The companion weights are written as sufficiently precise JSON numbers,
not float64 approximations: high-degree signed rules cancel hundreds of
digits. We check the canonical upper witness in exact integer arithmetic,
and the stored lower moments with the same Legendre rounding bound as
`verify_rigorous.newton_cotes_proof`. This is a joint exact witness, not
an interval search and not a claim of minimum count when nodes can move.
"""
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
import math

from newton_cotes import weights as nc_weights


TOL = Fraction(1,10**11)


def outward(value):
    """Convert a nonnegative rational bound to an outward-rounded float."""
    f = float(value)
    if not math.isfinite(f) or f < 0:
        raise ValueError('nonfinite Newton-Cotes residual bound')
    return math.nextafter(f, math.inf) if Fraction(f) < value else f


@lru_cache(maxsize=2)
def witness(m):
    if m < 2 or m % 2:
        raise ValueError('expected an odd number of closed Newton-Cotes grid points')
    half = tuple(nc_weights(m))
    upper = tuple(half[min(i,m-i)] for i in range(m+1))
    grid = tuple(range(-m,m+1,2))
    # Independently check the exact canonical high formula, including its
    # extra odd degree m+1. Clear denominators before repeated products.
    den = math.lcm(*(w.denominator for w in upper))
    terms = [int(w*den) for w in upper]
    for k in range(m+2):
        if (k+1)*sum(terms) != (0 if k%2 else 2*den*m**k):
            raise ArithmeticError('canonical Newton-Cotes witness failed its exact moment equation')
        terms = [t*a for t,a in zip(terms,grid)]
    c = tuple((-1)**i*math.comb(m,i) for i in range(m+1))
    return tuple(Fraction(a,m) for a in grid),upper,c


def best_lower(m, positive):
    """Return the optimal support of the lower rule on the canonical grid.

    Among equally small supports choose the smaller exact squared weight
    norm. The sum of squares is a quadratic in alpha, so selecting the
    closest alpha to its unconstrained minimum implements that tie-break
    without solving another moment system.
    """
    _, upper, c = witness(m)
    ratios = tuple(w/v for w,v in zip(upper,c))
    counts = Counter(ratios)
    if positive:
        lo = max(r for r,v in zip(ratios,c) if v<0)
        hi = min(r for r,v in zip(ratios,c) if v>0)
        candidates = [r for r in counts if lo<=r<=hi and r]
    else:
        candidates = [r for r in counts if r]
    if not candidates:
        raise ValueError('no nonzero admissible finite-difference coefficient')
    optimum = sum(w*v for w,v in zip(upper,c))/sum(v*v for v in c)
    alpha = min(candidates,key=lambda r:(-counts[r],abs(r-optimum),r))
    lower = tuple((i,w-alpha*v) for i,(w,v) in enumerate(zip(upper,c)) if w-alpha*v)
    if len(lower) >= m+1 or not lower or positive and any(w<=0 for _,w in lower):
        raise ArithmeticError('invalid finite-difference support or signs')
    return alpha,lower


def compute(degree, points, quality):
    if degree != points or degree < 3 or degree%2==0:
        raise ValueError('inconsistent odd-point Newton-Cotes degree')
    m = points-1
    _,lower = best_lower(m,quality.startswith('P'))
    q = 'NI' if any(w<0 for _,w in lower) else 'PI'
    # Match the original upper formula's precision policy, adding guard
    # digits for exact lower fit and persistence. Decimal keeps numerical
    # JSON values even if their coefficient has hundreds of digits.
    digits = max(120,m//3+50)
    with localcontext() as ctx:
        ctx.prec = digits
        rows = [[i, Decimal(w.numerator)/Decimal(w.denominator)] for i,w in lower]
    return dict(degree=degree-2,status='found',points=len(rows),quality=q,weights=rows)


def sign_quality(values):
    if any(w==0 for w in values):
        raise ValueError('zero weight in Newton-Cotes witness')
    return 'PI' if all(w>0 for w in values) else 'NI'


def stored_bound(degree, coordinates, weights, exact_x, exact_w):
    """Exact rational Legendre residual and distance enclosure.

    For |x|<=1, |P_k(x)|<=1 and |P'_k(x)|<=k^2. The triangle inequality
    bounds the maximum normalized stored residual through degree `degree`
    in all Legendre moments (and hence also the monomial residual).
    """
    if not (len(coordinates)==len(weights)==len(exact_x)==len(exact_w)):
        raise ValueError('inconsistent Newton-Cotes witness lengths')
    if any(abs(x)>1 for x in coordinates):
        raise ValueError('Newton-Cotes coordinates outside the fixed interval')
    radius = Fraction(0)
    distance = Fraction(0)
    for x,w,u,v in zip(coordinates,weights,exact_x,exact_w):
        dx,dw = abs(x-u),abs(w-v)
        radius += dw + abs(v)*degree*degree*dx
        distance = max(distance,dx,dw)
    return radius/2,distance


def certify(n, X, W, ix, lower_weights, q, qlower):
    """Independently verify one exact shared-node Newton-Cotes witness.

    Inputs are exact fractions from the stored decimal JSON tokens. Any
    candidate support is accepted if it describes a valid finite-difference
    companion, whether or not it was the optimally chosen ratio above.
    The next-degree moment is algebraically nonzero, even for grades where
    its absolute monomial value is below a floating-point tolerance.
    """
    m = len(W)-1
    if n != m+1 or m<2 or m%2 or len(X)!=len(W):
        raise ValueError('inconsistent odd-point Newton-Cotes rule')
    if any(len(x)!=1 for x in X) or len(ix)!=len(lower_weights) or not 1<=len(ix)<len(W):
        raise ValueError('invalid Newton-Cotes companion dimensions')
    if sorted(set(ix))!=list(ix) or min(ix)<0 or max(ix)>=len(W):
        raise ValueError('invalid Newton-Cotes companion support')
    grid,upper,c = witness(m)
    support = set(ix)
    omitted = next(i for i in range(m+1) if i not in support)
    alpha = upper[omitted]/c[omitted]
    if not alpha:
        raise ValueError('zero difference cannot give a distinct lower degree')
    lower_full = tuple(w-alpha*v for w,v in zip(upper,c))
    expected_ix = tuple(i for i,w in enumerate(lower_full) if w)
    if list(expected_ix)!=list(ix):
        raise ValueError('companion support is not the common exact grid witness')
    lower = tuple(lower_full[i] for i in ix)
    # Exact next-degree residual: sum lower_i x_i^m - integral x^m
    # = -alpha * m! * (2/m)^m. Never classify merely by a floating residual.
    next_defect = -alpha*math.factorial(m)*Fraction(2,m)**m
    if not next_defect:
        raise ArithmeticError('lower formula does not have the requested exact degree')
    if (sign_quality(upper)!=q or sign_quality(W)!=q or sign_quality(lower)!=qlower
            or sign_quality(lower_weights)!=qlower):
        raise ValueError('stored and exact Newton-Cotes weight signs disagree')
    coordinates = tuple(Fraction(x[0]) for x in X)
    hi_bound,hi_dist = stored_bound(n,coordinates,W,grid,upper)
    low_coordinates = [coordinates[i] for i in ix]
    low_grid = [grid[i] for i in ix]
    low_bound,low_dist = stored_bound(n-2,low_coordinates,lower_weights,low_grid,lower)
    # The next Legendre polynomial has leading coefficient C(2m,m)/2^m.
    # All its lower monomials have zero exact residual. This gives a
    # rigorous, well-scaled next-degree defect even when the ordinary
    # monomial residual is too tiny to distinguish by float64.
    next_legendre = abs(next_defect)*Fraction(math.comb(2*m,m),2**m)/2
    next_roundoff,_ = stored_bound(m,low_coordinates,lower_weights,low_grid,lower)
    if next_legendre-next_roundoff <= TOL:
        raise ValueError('next Legendre degree cannot be distinguished at the Atlas tolerance')
    # Reuse the stock Newton-Cotes witness closeness criterion on the upper
    # numbers. Ordinary binary64 lower proposals may still validly certify
    # if they meet the normal exact rational-witness distance and residual.
    if hi_bound>TOL or hi_dist>Fraction(1,10**48):
        raise ValueError('stored upper Newton-Cotes formula differs from its canonical witness')
    if low_bound>TOL or low_dist>Fraction(1,10**12):
        raise ValueError('stored lower Newton-Cotes residual or witness distance exceeds the Atlas tolerance')
    return dict(mode='joint-newton-cotes-rational',dist=outward(max(hi_dist,low_dist)),
                stored_res_bound=outward(low_bound))
