"""Exact projective certificates for antipodal rules on the unit 3-sphere.

A witness gives real linear forms v_i and coefficients c_i in a rational
tower of square roots. Check the identity
    sum_i c_i (v_i . x)^q = (sum_j x_j^2)^(q/2)
coefficient by coefficient, without numerical equation solving or trusting any
claim in the witness. The normalized measure on S^3 has
E[(v . x)^q] = gamma ||v||^q, gamma = E[x_1^q].
Thus +/-v_i/||v_i|| with normalized weights gamma c_i ||v_i||^q / 2
integrate degree q, and all lower even degrees by homogenization on the unit
sphere. Antipodes integrate every odd degree, including q+1.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
import math
import re

from flint import arb, ctx, fmpq
import numpy as np
from scipy.spatial import cKDTree


MODE = "exact-projective-sphere3"
TYPE = "projective-sqrt-tower-v1"
# Bound the certificate language, not the numerical proof/search system.
# A certificate outside this language is not accepted.
MAX_RADICALS = 6
MAX_PAIRS = 512
MAX_DEGREE = 24
MAX_TOKEN = 128
DIST_TOL = F(1, 10**12)
RATIONAL = re.compile(r"q:-?(?:0|[1-9][0-9]*)(?:/[1-9][0-9]*)?")


def rational(value):
    """Only tagged rational strings are valid, including all zero entries."""
    if not isinstance(value, str) or len(value) > MAX_TOKEN or not RATIONAL.fullmatch(value):
        raise ValueError("invalid tagged rational")
    return F(value[2:])


def coeffs(value, level):
    if not isinstance(value, list) or len(value) != 1 << level:
        raise ValueError("wrong algebraic basis length")
    return tuple(map(rational, value))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def scalar(value, level):
    return (F(value),) + (F(0),) * ((1 << level) - 1)


def arbq(q):
    return arb(fmpq(q.numerator, q.denominator))


def upper_fraction(value):
    upper = value.upper().fmpq()
    return F(int(upper.numerator), int(upper.denominator))


def compositions(total, dimension):
    """Generate each nonnegative exponent tuple of a fixed total once."""
    if dimension == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, dimension - 1):
            yield (first,) + rest


class Tower:
    """Rational quotient algebra, r_i^2 = a_i in the preceding algebra.

    No irreducibility test or division is necessary: evaluation at the
    specified positive real square roots is a homomorphism, so an equality
    of coefficient vectors also holds for their represented real numbers.
    """

    def __init__(self, radicands):
        if not isinstance(radicands, list) or len(radicands) > MAX_RADICALS:
            raise ValueError("invalid radical tower")
        self.radicands = tuple(coeffs(v, i) for i, v in enumerate(radicands))
        self.level = len(radicands)
        bases = [arb(1)]
        for radicand in self.radicands:
            value = sum((arbq(c) * b for c, b in zip(radicand, bases)), arb(0))
            if not value > 0:
                raise ValueError("radicand not certified strictly positive")
            root = value.sqrt()
            bases += [b * root for b in bases]
        self.bases = tuple(bases)
        self.mul = lru_cache(maxsize=16384)(self.multiply)

    def evaluate(self, value):
        return sum((arbq(c) * b for c, b in zip(value, self.bases)), arb(0))

    def multiply(self, level, a, b):
        if level == 0:
            return (a[0]*b[0],)
        half = 1 << (level - 1)
        a0, a1 = a[:half], a[half:]
        b0, b1 = b[:half], b[half:]
        low = self.mul(level-1, a0, b0)
        high = self.mul(level-1, a1, b1)
        low = add(low, self.mul(level-1, high, self.radicands[level-1]))
        high = add(self.mul(level-1, a0, b1), self.mul(level-1, a1, b0))
        return low + high

    def powers(self, value, degree):
        vals = [scalar(1, self.level)]
        for _ in range(degree):
            vals.append(self.mul(self.level, vals[-1], value))
        return vals


def moment_coefficient(exponents):
    """Coefficient of (sum x²)^(q/2) divided by multinomial(q; exponents)."""
    if any(e % 2 for e in exponents):
        return F(0)
    degree = sum(exponents)
    return F(math.factorial(degree//2)*math.prod(math.factorial(e) for e in exponents),
             math.factorial(degree)*math.prod(math.factorial(e//2) for e in exponents))


def verify_identity(tower, forms, degree):
    powers = [(c, [tower.powers(v, degree) for v in vector]) for vector, c in forms]
    level = tower.level
    for exponents in compositions(degree, 4):
        got = scalar(0, level)
        for coeff, values in powers:
            term = coeff
            for value, exponent in zip(values, exponents):
                term = tower.mul(level, term, value[exponent])
            got = add(got, term)
        if got != scalar(moment_coefficient(exponents), level):
            raise ValueError("projective identity fails at exponents %s" % (exponents,))


def verify_normalization(tower, forms, degree):
    """The total derived normalized mass must also equal one exactly."""
    from verify_4d import radial_moment
    level = tower.level
    total = scalar(0, level)
    for vector, coeff in forms:
        norm_squared = scalar(0, level)
        for v in vector:
            norm_squared = add(norm_squared, tower.mul(level, v, v))
        term = tower.powers(norm_squared, degree//2)[-1]
        total = add(total, tower.mul(level, coeff, term))
    gamma = radial_moment((degree, 0, 0, 0), True)
    if tower.mul(level, total, scalar(gamma, level)) != scalar(1, level):
        raise ValueError("projective weights do not normalize exactly")


def derive_nodes(tower, forms, degree):
    from verify_4d import radial_moment
    gamma = arbq(radial_moment((degree, 0, 0, 0), True))
    nodes, weights = [], []
    for vector, coefficient in forms:
        c = tower.evaluate(coefficient)
        v = tuple(tower.evaluate(value) for value in vector)
        norm_squared = sum((x*x for x in v), arb(0))
        if not c > 0 or not norm_squared > 0:
            raise ValueError("coefficient or form norm not certified positive")
        norm = norm_squared.sqrt()
        node = tuple(x/norm for x in v)
        weight = gamma*c*norm_squared**(degree//2)/2
        if not weight > 0:
            raise ValueError("derived weight not certified positive")
        nodes.extend((node, tuple(-x for x in node)))
        weights.extend((weight, weight))
    return nodes, weights


def match_nodes(Xq, Wq, nodes, weights):
    """A floating tree proposes a matching; Arb certifies every component.

    Distinct exact support is proved from disjoint certified neighborhoods
    of the supplied points, not from distinct floating-point approximations.
    """
    if len(Xq) != len(Wq) or len(nodes) != len(Xq):
        raise ValueError("projective support count mismatch")
    if any(len(row) != 4 for row in Xq):
        raise ValueError("wrong node dimension")
    mids = np.array([[float(x.mid()) for x in row] for row in nodes])
    _, indices = cKDTree(mids).query(np.array(Xq, dtype=float), p=np.inf)
    if len(set(map(int, indices))) != len(nodes):
        raise ValueError("projective support not matched bijectively")
    dist = F(0)
    for row, w, j in zip(Xq, Wq, indices):
        if w <= 0:
            raise ValueError("nonpositive stored weight")
        for actual, expected in zip(row, nodes[j]):
            dist = max(dist, upper_fraction(abs(arbq(actual)-expected)))
        dist = max(dist, upper_fraction(abs(arbq(w)-weights[j])))
    if dist > DIST_TOL:
        raise ValueError("stored rule differs from projective witness")
    # Two exactly equal nodes would require their matched decimal rows to
    # differ by <= 2*dist in every coordinate. Exclude that possibility using
    # exact rational comparisons, even if a witness lists a line twice.
    for a, b in combinations(Xq, 2):
        if max(abs(x-y) for x,y in zip(a,b)) <= 2*dist:
            raise ValueError("projective support not certified distinct")
    return dist


def prove(degree, Xq, Wq, witness):
    """Check a complete, input-bound witness; never fall back on failure."""
    old_prec = ctx.prec
    ctx.prec = max(old_prec, 160)
    try:
        if not isinstance(degree, int) or not 2 <= degree <= MAX_DEGREE + 1:
            raise ValueError("projective certificate degree unsupported")
        homogeneous_degree = degree - degree % 2
        if not isinstance(witness, dict) or set(witness) != {"type", "radicands", "forms"} or witness["type"] != TYPE:
            raise ValueError("invalid projective certificate type or fields")
        tower = Tower(witness["radicands"])
        raw = witness["forms"]
        if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_PAIRS or len(raw)*2 != len(Xq):
            raise ValueError("invalid projective forms count")
        forms = []
        for form in raw:
            if not isinstance(form, dict) or set(form) != {"coordinates", "coefficient"}:
                raise ValueError("invalid projective form fields")
            coordinates = form["coordinates"]
            if not isinstance(coordinates, list) or len(coordinates) != 4:
                raise ValueError("invalid projective form dimension")
            forms.append((tuple(coeffs(v, tower.level) for v in coordinates),
                          coeffs(form["coefficient"], tower.level)))
        nodes, weights = derive_nodes(tower, forms, homogeneous_degree)
        verify_identity(tower, forms, homogeneous_degree)
        verify_normalization(tower, forms, homogeneous_degree)
        dist = match_nodes(Xq, Wq, nodes, weights)
        return dict(proved=True, mode=MODE, dist_exact=dist, pos=True, neg=False,
                    homogeneous_degree=homogeneous_degree, projective_forms=len(forms))
    except (ValueError, ArithmeticError, TypeError, OverflowError) as error:
        return dict(proved=False, mode=MODE, reason=str(error))
    finally:
        ctx.prec = old_prec
