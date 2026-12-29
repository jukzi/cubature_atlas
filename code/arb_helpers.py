"""Small helpers for high-precision analytic rule construction using FLINT.

Keep ball enclosures throughout evaluation. Rule importers round their
coordinates and weights to double only when serializing the final table.
"""
from flint import arb, fmpq, fmpq_poly


def sqrt(x):
    return arb(x).sqrt()


def sin(x):
    return arb(x).sin()


def cos(x):
    return arb(x).cos()


def atan(x):
    return arb(x).atan()


def real_roots(coefficients):
    """Isolate all real roots of an exact polynomial (descending coefficients)."""
    polynomial = fmpq_poly(list(reversed(coefficients)))
    roots = []
    for z, multiplicity in polynomial.complex_roots():
        # Exact rational polynomial and certified isolated roots; a nonzero
        # imaginary component cannot be silently discarded.
        if not (z.imag.is_zero() and z.real.is_finite()):
            raise ValueError(f"expected a real root: {z}")
        roots.extend([z.real] * multiplicity)
    if len(roots) != polynomial.degree():
        raise ValueError("not all real roots were isolated")
    return sorted(roots, key=float)


def unique_points(rows):
    """Deduplicate orbit coordinates at their final binary64 representation.

    Non-exact Arb balls are not hashable. Keep original high-precision values
    for subsequent arithmetic, and deduplicate only the serialized nodes.
    """
    distinct = {}
    for row in rows:
        key = tuple(float(x) for x in row)
        distinct.setdefault(key, row)
    return [distinct[key] for key in sorted(distinct)]
