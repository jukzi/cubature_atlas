"""Gauss-Hermite rules for the domain line_gauss (the real line with the weight exp(-x^2) in the integral).

The m-point Gauss-Hermite rule has the exact degree 2m - 1, positive weights and weights that add up to sqrt(pi).
Nodes and weights are computed with 80 digits (Newton iteration on the orthonormal Hermite polynomials, starting from the
eigenvalues of the Jacobi matrix) and rounded to double precision.  Products for the planes and spaces are not stored.
Usage: python code/import_gauss_hermite.py --max-m 100
"""
import argparse
import os
import sys

from flint import arb
from import_precision import precision, sqrt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_io import dumps_rule

FAMILY = "gauss_hermite_1952"
TAG = "GH"
SOURCE = ("Gauss-Hermite quadrature (weight exp(-x^2) on the real line); the nodes are the zeros of the Hermite polynomial "
          "H_m, see H. E. Salzer, R. Zucker, R. Capuano, J. Res. Natl. Bur. Stand. 48 (1952) 111-116")


def orthonormal(m, x):
    """p_0 ... p_m at x, orthonormal for the weight exp(-x^2)."""
    p = [arb.pi() ** arb(-0.25)]
    p.append(x * sqrt(2) * p[0])
    for k in range(1, m):
        p.append(x * sqrt(arb(2) / (k + 1)) * p[k] - sqrt(arb(k) / (k + 1)) * p[k - 1])
    return p


@precision(80)
def rule(m):
    off = np.sqrt(np.arange(1, m) / 2.0)
    guess = np.linalg.eigvalsh(np.diag(off, 1) + np.diag(off, -1)) if m > 1 else np.array([0.0])
    nodes, weights = [], []
    for g in guess:
        x = arb(float(g))
        for _ in range(30):
            p = orthonormal(m, x)
            dx = p[m] / (sqrt(2 * m) * p[m - 1])
            x = (x - dx).mid()
            if abs(dx) < arb(10) ** -55:
                break
        p = orthonormal(m, x)
        nodes.append(0.0 if abs(x) < arb(10) ** -40 else float(x))
        weights.append(float(1 / sum(v * v for v in p[:m])))
    return nodes, weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-m", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "rules", "literature", "1d", "line_gauss", "sym", FAMILY))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for m in range(1, a.max_m + 1):
        nodes, weights = rule(m)
        n = 2 * m - 1
        rid = "CA-E1-%02d-%d-PI-%s" % (n, m, TAG)
        r = {"id": rid, "family": FAMILY, "domain": "line_gauss", "dimension": 1, "degree": n, "points": m, "quality": "PI",
             "origin": "literature", "author": "Gauss, Hermite", "source": SOURCE,
             "method": "m-point Gauss-Hermite rule, nodes from Newton's method on the orthonormal Hermite polynomials in 80 digits, rounded to double precision",
             "reproduce": {"script": "code/import_gauss_hermite.py", "seed": None, "command": "python code/import_gauss_hermite.py --max-m %d" % a.max_m},
             "nodes": [[x] for x in nodes], "weights": weights}
        with open(os.path.join(a.out, rid + ".json"), "w", encoding="utf8") as fh:
            fh.write(dumps_rule(r))
    print("wrote", a.max_m, "rules to", a.out)


if __name__ == "__main__":
    main()
