"""Shared high-precision support for numerical evaluation of published formulas."""
from functools import wraps
import math
from flint import arb, ctx


def precision(digits):
    def decorate(func):
        @wraps(func)
        def wrapped(*args, **kwargs):
            with ctx.workdps(digits):
                return func(*args, **kwargs)
        return wrapped
    return decorate


def sqrt(value):
    return arb(value).sqrt()


def decimal(value, digits):
    """Print the chosen significant digits, never an interval-valued JSON token."""
    return arb(value).str(digits, radius=False)


def double_factorial(n):
    return math.prod(range(n, 0, -2))


def unique_points(points):
    """Deduplicate exact repeated orbit coordinates without binary64 rounding."""
    result = {}
    for point in points:
        key = tuple(arb(x).mid().fmpq() for x in point)
        result.setdefault(key, point)
    return [result[k] for k in sorted(result)]
