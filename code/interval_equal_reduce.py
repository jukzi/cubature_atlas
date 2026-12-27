"""Remove the center of an odd equal-weight interval design and maximize spacing."""
import argparse
import shlex
import sys

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.optimize import least_squares, minimize

from equal_weights_search import rule_dict, write_rule_file


def moments(n, degree):
    """Reflection cancels odd moments. Differentiate even Legendre modes by summing odd ones."""
    center = legvander([0.], degree)[0, 2::2] * (n % 2)

    def residual(y):
        return (2 * legvander(y, degree)[:, 2::2].sum(0) + center) / n

    def derivative(y):
        terms = legvander(y, degree - 1)[:, 1::2] * np.arange(3, 2 * degree + 1, 4)
        return 2 / n * np.cumsum(terms.T, axis=0)

    return residual, derivative


def reduce_interval(n, degree):
    """Fit the odd midpoint grid first, then drop zero and refit with spacing constraints."""
    f, jac = moments(n + 1, degree)
    grid = (2 * np.arange(n // 2) + 2) / (n + 1)
    fit = least_squares(f, grid, jac=jac, bounds=(0, 1), gtol=1e-15,
                        ftol=1e-14, xtol=1e-14, max_nfev=300)
    f, jac = moments(n, degree)
    start = np.r_[np.sort(fit.x), 0.]

    def gaps(z):
        """Last variable bounds all positive-half gaps including distances to 0 and 1."""
        return np.diff(np.r_[0, z[:-1], 1]) - z[-1]

    basis = np.eye(len(start))
    matrix = np.column_stack([gaps(e) - gaps(e * 0) for e in basis])
    constraints = [
        dict(type="eq", fun=lambda z: f(z[:-1]),
             jac=lambda z: np.c_[jac(z[:-1]), np.zeros(degree // 2)]),
        dict(type="ineq", fun=gaps, jac=lambda z: matrix),
    ]
    result = minimize(lambda z: -z[-1], start, jac=lambda z: -basis[-1],
                      constraints=constraints, method="SLSQP",
                      options={"ftol": 1e-13, "maxiter": 150})
    y = result.x[:-1]
    if not (np.min(np.diff(np.r_[0, y, 1])) > 0 and max(abs(f(y))) < 1e-13):
        raise ValueError(f"No separated rule found ({result.message})")
    return np.r_[-y[::-1], y]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if any(v < 2 or v % 2 for v in (args.degree, args.points)):
        parser.error("Use positive even degree and point count")
    nodes = reduce_interval(args.points, args.degree)
    command = "OPENBLAS_NUM_THREADS=1 python " + shlex.join(sys.argv)
    method = "Fit odd midpoint grid, drop center, refit even Legendre moments with SLSQP maximizing separation."
    rule = rule_dict("interval", args.degree, nodes[:, None], command, None, method)
    rule.update(author="OpenAI Codex (AI-assisted)", status="proposed", symmetry="full")
    rule["reproduce"]["script"] = "code/interval_equal_reduce.py"
    print(write_rule_file(rule, args.out))


if __name__ == "__main__":
    main()
