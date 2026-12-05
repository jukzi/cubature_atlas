"""Prove the 16-node lower bound for PI cubature of degree 8 on the square.

    python code/check_square8_boxes.py  # requires Singular, SymPy and NumPy

The degree-4 moment matrix is positive definite of rank 15, so fewer
than 15 nodes are impossible. With exactly 15 nodes, the degree-5 moment
matrix must have the same rank, giving the flat-extension equations. Compute their
lexicographic Gröbner basis over the rationals with Singular and enclose
all real roots via univariate isolation in SymPy. For each box, use
floating point to suggest p, then bound L((1 ± x)p²) or L((1 ± y)p²)
over the entire box with exact fractions. A negative upper bound excludes
support in the closed square, since p² is nonnegative at every node.
"""
import argparse
from fractions import Fraction
from math import ceil
import subprocess

import numpy as np
from sympy import Poly, QQ, Rational, symbols, sympify

from flat_ext_square8 import A, equations, exact, mon4, to_msolve


def lex_basis(singular):
    names = [f"y{i}" for i in range(10)]
    variables = ",".join([*names, "t"])
    polynomials = [to_msolve(f) for f in equations]
    separator = "+".join(f"{i + 1}*{name}" for i, name in enumerate(names))
    generators = ",\n".join([*polynomials, f"t-({separator})"])
    program = f"""
ring graded = 0,({variables}),dp;
ideal moments = {generators};
option(redSB);
ideal gb = std(moments);
ring lex = 0,({variables}),lp;
ideal shape = fglm(graded, gb);
short = 0;
print("BEGIN BASIS");
for (int i = 1; i <= size(shape); i++) {{ print(shape[i]); }}
print("END BASIS");
quit;
"""
    result = subprocess.run([singular, "-q"], input=program, text=True,
                            capture_output=True, check=True)
    _, marker, output = result.stdout.partition("BEGIN BASIS\n")
    output, end, _ = output.partition("END BASIS")
    if not marker or not end:
        raise RuntimeError(f"Singular did not return a basis:\n{result.stdout}{result.stderr}")
    y = symbols("y0:10")
    t = symbols("t")
    names = {str(v): v for v in (*y, t)}
    basis = [Poly(sympify(line.replace("^", "**"), locals=names), *y, t, domain=QQ)
             for line in output.splitlines() if line.strip()]

    # Validate shape position: one univariate equation and one formula
    # y_i = q_i(t) per original moment, with no division by a variable.
    if len(basis) != 11 or basis[0].as_expr().free_symbols != {t}:
        raise RuntimeError("Expected a univariate polynomial in the lexicographic basis")
    eliminant = Poly(basis[0].as_expr(), t, domain=QQ)
    coordinates = {}
    for polynomial in basis[1:]:
        expr = polynomial.as_expr()
        (variable,) = expr.free_symbols - {t}
        tail = expr - expr.coeff(variable) * variable
        coordinates[variable] = Poly(-tail / expr.coeff(variable), t, domain=QQ)
    if coordinates.keys() != set(y):
        raise RuntimeError("Expected one coordinate polynomial for each moment")
    return eliminant, [coordinates[v] for v in y]


def polynomial_range(poly, lo, hi):
    lower = upper = Fraction(0)
    for coefficient in poly.all_coeffs():
        products = (lower * lo, lower * hi, upper * lo, upper * hi)
        exact_coefficient = Fraction(int(coefficient.p), int(coefficient.q))
        lower = min(products) + exact_coefficient
        upper = max(products) + exact_coefficient
    return lower, upper


def isolate(eliminant, coordinates):
    boxes = []
    for (lo, hi), _ in eliminant.intervals(eps=Rational(1, 10**50)):
        lo = Fraction(int(lo.p), int(lo.q))
        hi = Fraction(int(hi.p), int(hi.q))
        boxes.append([polynomial_range(poly, lo, hi) for poly in coordinates])
    return boxes


def localizers():
    for axis, variable in enumerate(("x", "y")):
        for sign in (-1, 1):
            matrix = []
            for i, p in enumerate(mon4):
                row = []
                for j, q in enumerate(mon4):
                    a = p[0] + q[0] + (axis == 0)
                    b = p[1] + q[1] + (axis == 1)
                    if a + b == 9:
                        row.append((A[i][j], a))
                    else:
                        row.append((A[i][j] + sign * exact(a, b), None))
                matrix.append(row)
            yield variable, sign, matrix


def negative_witness(box):
    midpoints = [(lo + hi) / 2 for lo, hi in box]
    for variable, sign, matrix in localizers():
        midpoint_matrix = np.array([
            [float(c if k is None else c + sign * midpoints[k]) for c, k in row]
            for row in matrix
        ])
        eigenvalues, vectors = np.linalg.eigh(midpoint_matrix)
        if eigenvalues[0] >= 0:
            continue
        coefficients = [round(float(v) * 10**6) for v in vectors[:, 0]]
        constant = Fraction(0)
        linear = [0] * 10
        for vi, row in zip(coefficients, matrix):
            for vj, (c, k) in zip(coefficients, row):
                constant += vi * vj * c
                if k is not None:
                    linear[k] += sign * vi * vj
        upper = constant + sum(
            max(c * lo, c * hi) for c, (lo, hi) in zip(linear, box)
        )
        if upper < 0:
            return variable, sign, coefficients, upper
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--singular", default="Singular", help="Path to Singular")
    args = parser.parse_args()
    eliminant, coordinates = lex_basis(args.singular)
    boxes = isolate(eliminant, coordinates)
    print(f"Elimination degree {eliminant.degree()}, {len(boxes)} real solutions")
    excluded = 0
    for i, box in enumerate(boxes, 1):
        witness = negative_witness(box)
        if witness is None:
            print(f"Box {i}: unresolved")
            continue
        variable, sign, coefficients, upper = witness
        integer_bound = ceil(upper)
        bound = integer_bound if integer_bound < 0 else upper
        print(f"Box {i}: L((1 {sign:+d}*{variable}) p^2) <= {bound} < 0, p = {coefficients}")
        excluded += 1
    print(f"Excluded {excluded} of {len(boxes)} real boxes")
    return int(excluded != len(boxes))


if __name__ == "__main__":
    raise SystemExit(main())
