"""Exact Gaussian cubature witnesses formed by coordinate-sign orbits.

A witness supplies squared coordinates in Q(sqrt(D)) and rational weights
normalized by pi**(dimension/2). Each orbit consists of every independent
sign choice on its nonzero coordinates. All odd moments vanish; even moments
are verified by exact rational-pair arithmetic, not numerical fitting or rank
selection. Arb then bounds the distance from a bijective matching of the
stored nodes and weights to this exact rule. There is no family-specific
acceptance or dependence on a published formula.
"""
from fractions import Fraction
from itertools import product
import math
import re

import numpy as np
from flint import arb, ctx

MODE = "gaussian-exact-sign-orbits"
# Bounds on the optional declarative certificate, not on normal Gaussian proofs.
MAX_NODES = 4096
MAX_DEGREE = 128
MAX_EVEN_TERM_COUNT = 1000000
MAX_RADICAND = 1000000
MAX_RATIONAL_LENGTH = 100
MAX_DISTANCE = Fraction(1, 10**12)
RATIONAL_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:/[1-9][0-9]*)?\Z")
ZERO = (Fraction(0), Fraction(0))
ONE = (Fraction(1), Fraction(0))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _rational(value):
    _require(isinstance(value, str) and len(value) <= MAX_RATIONAL_LENGTH
             and RATIONAL_RE.fullmatch(value), "invalid rational literal")
    return Fraction(value)


def _pair(value):
    _require(isinstance(value, list) and len(value) == 2,
             "squared coordinate must be a rational pair")
    return tuple(map(_rational, value))


def _squarefree(value):
    return (type(value) is int and 2 <= value <= MAX_RADICAND
            and all(value % (i*i) for i in range(2, math.isqrt(value)+1)))


def _add(a, b):
    return a[0]+b[0], a[1]+b[1]


def _mul(a, b, radicand):
    return a[0]*b[0]+radicand*a[1]*b[1], a[0]*b[1]+a[1]*b[0]


def _sign(a, radicand):
    """Sign of an exact a+b*sqrt(D), no floating-point comparison."""
    x, y = a
    if not y:
        return (x > 0) - (x < 0)
    if not x or (x > 0) == (y > 0):
        return (y > 0) - (y < 0)
    comparison = x*x-radicand*y*y
    # A nonzero rational pair with square-free D>1 cannot be exactly zero.
    return (1 if comparison > 0 else -1) * (1 if x > 0 else -1)


def _parse(n, d, count, witness):
    _require(isinstance(witness, dict) and set(witness) == {"radicand", "sign_orbits"},
             "invalid witness fields")
    radicand = witness["radicand"]
    _require(_squarefree(radicand), "radicand must be a bounded square-free integer >1")
    sign_orbits = witness["sign_orbits"]
    _require(isinstance(sign_orbits, list) and 0 < len(sign_orbits) <= count <= MAX_NODES,
             "invalid witness orbit/node count")
    _require(math.comb(n//2+d, d)*len(sign_orbits) <= MAX_EVEN_TERM_COUNT,
             "optional witness is too large")
    orbits = []
    supports = set()
    expanded = 0
    for orbit in sign_orbits:
        _require(isinstance(orbit, dict) and set(orbit) == {"squared_coordinates", "normalized_weight"},
                 "invalid orbit fields")
        raw = orbit["squared_coordinates"]
        _require(isinstance(raw, list) and len(raw) == d, "wrong coordinate dimension")
        coords = tuple(map(_pair, raw))
        _require(all(_sign(x, radicand) >= 0 for x in coords), "negative squared coordinate")
        _require(coords not in supports, "duplicate sign orbit")
        supports.add(coords)
        weight = _rational(orbit["normalized_weight"])
        _require(weight != 0, "zero witness weight")
        multiplicity = 2 ** sum(x != ZERO for x in coords)
        expanded += multiplicity
        _require(expanded <= count, "more witness nodes than stored nodes")
        orbits.append((coords, weight, multiplicity))
    _require(expanded == count, "missing witness nodes")
    return radicand, orbits


def _even_exponents(d, n):
    """Tuples of half-exponents with total degree at most n (pruned recursion)."""
    if d == 0:
        yield ()
    else:
        for k in range(n+1):
            yield from ((k,)+tail for tail in _even_exponents(d-1, n-k))


def _verify_moments(n, d, radicand, orbits):
    half_degree = n//2
    exact = [Fraction(math.factorial(2*k), 4**k*math.factorial(k))
             for k in range(half_degree+1)]
    tables = []
    for coords, weight, multiplicity in orbits:
        powers = []
        for x in coords:
            vals = [ONE]
            for _ in range(half_degree):
                vals.append(_mul(vals[-1], x, radicand))
            powers.append(vals)
        tables.append((powers, weight*multiplicity))
    for e in _even_exponents(d, half_degree):
        total = ZERO
        for powers, weight in tables:
            term = (weight, Fraction(0))
            for k, vals in zip(e, powers):
                term = _mul(term, vals[k], radicand)
            total = _add(total, term)
        _require(total == (math.prod(exact[k] for k in e), Fraction(0)),
                 f"exact moment failed for exponent {tuple(2*k for k in e)}")


def _arb_fraction(value):
    return arb(value.numerator)/value.denominator


def _match(n, d, Xq, Wq, radicand, orbits):
    """Float matching only proposes a permutation; every bound is exact/Arb."""
    # The caller uses high precision for stored moments; preserve its context.
    old_prec = ctx.prec
    try:
        ctx.prec = max(200, old_prec)
        root = arb(radicand).sqrt()
        volume = arb.pi()**(arb(d)/2)
        distance_limit = _arb_fraction(MAX_DISTANCE)
        stored = np.array([[float(v) for v in node] for node in Xq])
        _require(stored.shape == (len(Wq), d) and np.isfinite(stored).all(),
                 "invalid stored coordinates")
        matched = set()
        max_distance = 0.0
        for coords, weight, _ in orbits:
            magnitudes = []
            for x in coords:
                # Avoid relying on an interval straddling zero to certify a sign.
                if x == ZERO:
                    magnitudes.append(arb(0))
                else:
                    value = _arb_fraction(x[0])+_arb_fraction(x[1])*root
                    _require(value > 0, "nonpositive radical enclosure")
                    magnitudes.append(value.sqrt())
            choices = [(1,) if x == ZERO else (-1, 1) for x in coords]
            exact_weight = _arb_fraction(weight)*volume
            for signs in product(*choices):
                point = [sign*value for sign, value in zip(signs, magnitudes)]
                approximate = np.array([float(v) for v in point])
                _require(np.isfinite(approximate).all(), "nonfinite witness approximation")
                index = int(np.argmin(np.max(np.abs(stored-approximate), axis=1)))
                _require(index not in matched, "witness matching not bijective")
                matched.add(index)
                _require(Wq[index] != 0 and ((Wq[index] > 0) == (weight > 0)),
                         "stored and witness weight signs differ")
                differences = [abs(_arb_fraction(v)-w) for v,w in zip(Xq[index],point)]
                differences.append(abs(_arb_fraction(Wq[index])-exact_weight))
                for error in differences:
                    _require(error < distance_limit, "stored numbers do not match exact witness")
                    max_distance = max(max_distance, math.nextafter(float(error.abs_upper()), math.inf))
        _require(len(matched) == len(Wq), "witness matching incomplete")
    finally:
        ctx.prec = old_prec
    positive = all(weight > 0 for _,weight,_ in orbits)
    quality = "PI" if positive else "NI"
    # Every witness node lies in R^d. Odd moments vanish by complete sign orbits.
    return dict(proved=True, mode=MODE, inside=True, outside=False,
                dist=max_distance, equations=math.comb(n+d,d), unknowns=0,
                pos=positive, neg=not positive, weights_proved=quality[0],
                quality_proved=quality, sign_orbits=len(orbits))


def prove(n, d, Xq, Wq, witness):
    """Verify a declarative, exact algebraic witness, or return a failure reason.

    This is in addition to the mandatory rigorous stored-number residual check.
    A certificate cannot change the math, select equations, override inputs,
    or declare its own tolerance/quality. Malformed input fails closed.
    """
    try:
        _require(type(n) is int and 0 <= n <= MAX_DEGREE and type(d) is int and 1 <= d <= 4,
                 "invalid degree/dimension")
        _require(len(Xq) == len(Wq) and all(len(row) == d for row in Xq),
                 "stored support dimension/count mismatch")
        radicand, orbits = _parse(n, d, len(Wq), witness)
        _verify_moments(n, d, radicand, orbits)
        return _match(n, d, Xq, Wq, radicand, orbits), None
    except (ArithmeticError, ValueError, TypeError, OverflowError) as exc:
        return None, str(exc)
