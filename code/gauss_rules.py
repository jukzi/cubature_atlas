"""gauss_rules: Gauss-Legendre and collapsed Gauss-Jacobi tables (once) and the rule files made from them, computed with ball arithmetic (python-flint).

The m-point Gauss-Legendre rule on [-1, 1] is exact for the degree 2m - 1.  The product rules use m points per direction:
  interval  [-1, 1]                    m nodes, weights sum to 2
  square    [-1, 1]^2                  m^2 nodes (tensor product)
  cube      [-1, 1]^3                  m^3 nodes (tensor product)
  triangle  (0,0), (1,0), (0,1)        m^2 nodes (collapsed coordinates, Gauss-Jacobi (1, 0) in the second direction)
  tetra     (0,0,0), (1,0,0), (0,1,0), (0,0,1)   m^3 nodes (Gauss-Jacobi (1, 0) and (2, 0))
  pyramid   base [-1, 1]^2 at z = 0, apex (0, 0, 1)   m^3 nodes (Gauss-Jacobi (2, 0) in z)
Every product rule is exact for the total degree 2m - 1 and has positive weights and nodes inside the domain (quality PI).
The one-dimensional nodes and weights are computed with 800-bit arithmetic (Newton iteration on the Jacobi polynomials)
and rounded to double precision; the products and the coordinate maps are formed in double precision.

    python code/gauss_rules.py --tables      # once: reference_data/gauss_tables.json (ball arithmetic)
    python code/gauss_rules.py --all         # rule files of interval (m up to 101), square and triangle (m up to 76) from the stored tables
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from flint import arb, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_io import dumps_rule
from gauss_tables import DIM, MAX_M as TABLE_M, SYM, TABLES, load_tables, product_rule

PREC = 800
# highest order m: degree 2m - 1 >= 200, 150, 100 covers every degree up to the limit of the atlas
MAX_M = {"interval": 101, "square": 76, "triangle": 76}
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


def make_tables(max_m):
    """{a: {m: (nodes, weights)}} for a = 0, 1, 2 and m = 1 ... max_m, rounded to double precision."""
    out = {}
    for a in (0, 1, 2):
        out[a] = {}
        for m in range(1, max_m + 1):
            xs, ws = jacobi_rule(m, a)
            out[a][m] = ([float(x) for x in xs], [float(w) for w in ws])
    return out


def write_tables(path, max_m):
    T = make_tables(max_m)
    blocks = []
    for a in (0, 1, 2):
        rows = ['   "%d": [%s, %s]' % (m, json.dumps(T[a][m][0]), json.dumps(T[a][m][1])) for m in range(1, max_m + 1)]
        blocks.append('  "%d": {\n%s\n  }' % (a, ",\n".join(rows)))
    text = ('{\n "format": "Gauss-Jacobi tables: weight (1 - t)^a on [-1, 1], m-point rule as [nodes, weights]; computed by '
            'code/gauss_rules.py --tables with %d-bit ball arithmetic and rounded to double precision",\n "tables": {\n%s\n }\n}\n'
            % (PREC, ",\n".join(blocks)))
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        fh.write(text)


def rule_dict(domain, m, P, W):
    deg = 2 * m - 1
    n = len(W)
    rid = "CA-%s-%02d-%d-PI-GL" % (SYM[domain], deg, n)
    cmd = "python code/gauss_rules.py --domain %s --orders %d --out rules/gauss_legendre/%s" % (domain, m, domain)
    return {
        "id": rid,
        "family": "gauss_legendre",
        "domain": domain,
        "dimension": DIM[domain],
        "degree": deg,
        "points": n,
        "quality": "PI",
        "origin": "literature",
        "method": ("%d-point Gauss-Legendre rule per direction, %s; one-dimensional nodes and weights from Newton's method on the "
                   "Jacobi polynomials in %d-bit ball arithmetic, rounded to double precision"
                   % (m, "tensor product" if domain in ("interval", "square", "cube") else "collapsed coordinates with Gauss-Jacobi rules", PREC)),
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", action="store_true", help="compute the one-dimensional tables once and write reference_data/gauss_tables.json")
    ap.add_argument("--domain", choices=sorted(SYM))
    ap.add_argument("--orders", help="orders m, e.g. 1-20,25 (default: all up to the limit of the domain)")
    ap.add_argument("--out", help="output directory (default: rules/gauss_legendre/<domain>)")
    ap.add_argument("--all", action="store_true", help="the rule files of interval, square and triangle for the full order range")
    args = ap.parse_args()
    if args.tables:
        write_tables(TABLES, TABLE_M)
        print("wrote %s" % TABLES, file=sys.stderr)
        return
    doms = sorted(MAX_M) if args.all else [args.domain]
    if not doms or doms == [None]:
        ap.error("give --tables, --domain or --all")
    for dom in doms:
        orders = parse_orders(args.orders) if args.orders else range(1, MAX_M.get(dom, TABLE_M) + 1)
        out = args.out or os.path.join(HERE, "..", "rules", "gauss_legendre", dom)
        os.makedirs(out, exist_ok=True)
        for m in orders:
            P, W = product_rule(dom, m)
            rule = rule_dict(dom, m, P, W)
            with open(os.path.join(out, rule["id"] + ".json"), "w", encoding="utf8", newline="\n") as fh:
                fh.write(dumps_rule(rule))
            print("wrote %s" % rule["id"], file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
