"""Compute stored one-dimensional Gauss-Legendre rules with ball arithmetic (python-flint).
Multidimensional products are generated on demand; the repository stores only the interval rules.

The m-point Gauss-Legendre rule on [-1, 1] is exact for the degree 2m - 1.  The product rules use m points per direction:
  interval  [-1, 1]                    m nodes, weights sum to 2
  square    [-1, 1]^2                  m^2 nodes (tensor product)
  triangle  (0,0), (1,0), (0,1)        m^2 nodes (collapsed coordinates, Gauss-Jacobi (1, 0) in the second direction)
Every rule is exact for the total degree 2m - 1 and has positive weights and nodes inside the domain (quality PI).
High interval samples use Arb Legendre roots and weights at 256 bits.
The regular tables are computed with 800-bit arithmetic (Newton iteration on the Jacobi polynomials)
and rounded to double precision; the products and the coordinate maps are formed in double precision
(tools/gauss_proof.py: product_rule, also for cube, tetrahedron and pyramid).  No multidimensional product is stored in the repository.

Usage:
    python code/gauss_rules.py --all         # stored interval rules only (m up to 101)
    python code/gauss_rules.py --domain square --orders 1-10 --out /tmp/test
Proof: python tools/verify_gauss_rules.py --save
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from flint import arb, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_io import dumps_rule
from rule_paths import domain_directory
from gauss_proof import product_rule

PREC = 800
# highest order m: degree 2m - 1 >= 200, 150, 100 covers every degree up to the limit of the atlas
MAX_M = {"interval": 101, "square": 76, "triangle": 76}
SYM = {"interval": "C1", "triangle": "T2", "square": "C2", "tetra": "T3", "cube": "C3", "pyramid": "P3"}
DIM = {"interval": 1, "triangle": 2, "square": 2, "tetra": 3, "cube": 3, "pyramid": 3}
# the Jacobi parameter a of the weight (1 - x)^a of the direction that collapses the domain
SOURCE = ("Gauss-Legendre quadrature (C. F. Gauss, 1814; C. G. J. Jacobi, 1826) as a tensor product, "
          "on triangle, tetrahedron and pyramid in collapsed coordinates with Gauss-Jacobi rules (Duffy transformation)")


def jacobi_float_guess(m, a):
    """Double-precision Gauss-Jacobi nodes for the weight (1 - x)^a (Golub-Welsch), as starting values."""
    diag = np.zeros(m)
    off = np.zeros(max(m - 1, 0))
    for i in range(m):
        den = (2 * i + a) * (2 * i + a + 2)
        diag[i] = -a * a / den if den != 0 else -a / (a + 2)
    for i in range(1, m):
        num = 4 * i * (i + a) * i * (i + a)
        den = (2 * i + a) ** 2 * (2 * i + a + 1) * (2 * i + a - 1)
        off[i - 1] = math.sqrt(num / den)
    j = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    return np.linalg.eigvalsh(j)


def jacobi_rule(m, a):
    """Nodes and weights of the m-point Gauss-Jacobi rule for the weight (1 - x)^a on [-1, 1] as arb values (ascending)."""
    ctx.prec = PREC
    xs = []
    ws = []
    for x0 in jacobi_float_guess(m, a):
        x = arb(float(x0))
        for _ in range(8):
            p = arb.jacobi_p(x, m, a, 0)
            # d/dx P_m^(a,0) = (m + a + 1) / 2 * P_{m-1}^(a+1,1)
            dp = arb(m + a + 1) / 2 * arb.jacobi_p(x, m - 1, a + 1, 1) if m > 1 else arb(a + 2) / 2
            x = (x - p / dp).mid()
        p = arb.jacobi_p(x, m, a, 0)
        dp = arb(m + a + 1) / 2 * arb.jacobi_p(x, m - 1, a + 1, 1) if m > 1 else arb(a + 2) / 2
        # weight of the Gauss-Jacobi rule: Gamma(m+a+1) Gamma(m+1) / (Gamma(m+a+1) m!) 2^(a+1) / ((1-x^2) dp^2) with b = 0
        w = arb(2) ** (a + 1) / ((1 - x * x) * dp * dp)
        xs.append(x)
        ws.append(w)
    order = sorted(range(m), key=lambda i: float(xs[i]))
    return [xs[i] for i in order], [ws[i] for i in order]


def legendre_rule(m):
    return jacobi_rule(m, 0)


def tables(m):
    """{a: (nodes, weights)} of the m-point rules for the weights (1 - t)^a, a = 0, 1, 2, rounded to double precision."""
    out = {}
    for a in (0, 1, 2):
        xs, ws = jacobi_rule(m, a)
        out[a] = ([float(x) for x in xs], [float(w) for w in ws])
    return out


def rule_dict(domain, m, P, W):
    deg = 2 * m - 1
    n = len(W)
    rid = "CA-%s-%02d-%d-PI-GL" % (SYM[domain], deg, n)
    folder = domain_directory(Path("rules"), "gauss_legendre", domain).as_posix() if domain == "interval" else "DIR"
    cmd = "python code/gauss_rules.py --domain %s --orders %d --out %s" % (domain, m, folder)
    method = ("%d-point Gauss-Legendre rule per direction, %s; one-dimensional nodes and weights from Newton's method on the "
              "Jacobi polynomials in %d-bit ball arithmetic, rounded to double precision"
              % (m, "tensor product" if domain in ("interval", "square", "cube") else "collapsed coordinates with Gauss-Jacobi rules", PREC))
    if domain == "interval" and m > MAX_M["interval"]:
        method = f"{m}-point Gauss-Legendre rule from Arb Legendre roots and weights at 256 bits, rounded to double precision"
    return {
        "id": rid,
        "family": "gauss_legendre",
        "domain": domain,
        "dimension": DIM[domain],
        "degree": deg,
        "points": n,
        "quality": "PI",
        "origin": "literature",
        "method": method,
        "author": "C. F. Gauss",
        "source": SOURCE,
        "reproduce": {"script": "code/gauss_rules.py", "seed": None, "command": cmd},
        "status": "proven",
        "nodes": P,
        "weights": W,
    }


def parse_orders(text):
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def interval_sample(m):
    """High orders can lose precision in the general Jacobi Newton iteration."""
    with ctx.workprec(256):
        pairs = [arb.legendre_p_root(m, k, weight=True) for k in reversed(range(m))]
        if not all(x.is_finite() and w > 0 and abs(x) < 1 for x, w in pairs):
            raise ArithmeticError("Invalid Gauss-Legendre enclosure")
        return [[float(x)] for x, w in pairs], [float(w) for x, w in pairs]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--domain", choices=sorted(MAX_M))
    ap.add_argument("--orders", help="orders m, e.g. 1-20,25 (default: all up to the limit of the domain)")
    ap.add_argument("--out", help="output directory (required for a multidimensional export)")
    ap.add_argument("--all", action="store_true", help="generate the stored interval rules only")
    args = ap.parse_args()
    doms = ["interval"] if args.all else [args.domain]
    if not doms or doms == [None]:
        ap.error("give --domain or --all")
    for dom in doms:
        if dom != "interval" and not args.out:
            ap.error("multidimensional products are computed on demand; an explicit --out is required for export")
        orders = parse_orders(args.orders) if args.orders else range(1, MAX_M[dom] + 1)
        out = args.out or str(domain_directory(os.path.join(HERE, "..", "rules"), "gauss_legendre", dom))
        os.makedirs(out, exist_ok=True)
        for m in orders:
            if dom == "interval" and m > MAX_M["interval"]:
                P, W = interval_sample(m)
            else:
                P, W = product_rule(dom, m, tables(m))
            rule = rule_dict(dom, m, P, W)
            with open(os.path.join(out, rule["id"] + ".json"), "w", encoding="utf8", newline="\n") as fh:
                fh.write(dumps_rule(rule))
            print("wrote %s" % rule["id"], file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
