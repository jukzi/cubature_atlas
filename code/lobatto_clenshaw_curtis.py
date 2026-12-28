"""lobatto_clenshaw_curtis: the rule files of the families gauss_lobatto and clenshaw_curtis on the interval [-1, 1],
computed with ball arithmetic (python-flint) and rounded to double precision.

  gauss_lobatto     N nodes: both end points and the zeros of P'_{N-1}, exact for the degree 2N - 3
  clenshaw_curtis   N nodes cos(pi k / (N - 1)), interpolatory, exact for the degree N (N odd) or 1 (N = 2)
All weights are positive and all nodes lie in the closed interval (quality PI).

Usage:
    python code/lobatto_clenshaw_curtis.py                      # both families, every degree up to 200 is covered
    python code/lobatto_clenshaw_curtis.py --family clenshaw_curtis --nodes 5
Proof: python tools/verify_rigorous.py --strict --save rules/literature/1d/gauss_lobatto_1852/interval/*.json rules/literature/1d/clenshaw_curtis_1960/interval/*.json
"""
import argparse
import math
import os
import sys

from flint import arb, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_io import dumps_rule

PREC = 800
MAX_DEGREE = 200
TAG = {"gauss_lobatto": "LOB", "clenshaw_curtis": "CC"}
AUTHOR = {"gauss_lobatto": "R. Lobatto", "clenshaw_curtis": "C. W. Clenshaw, A. R. Curtis"}
METHOD = {
    "gauss_lobatto": "%d-point Gauss-Lobatto rule: end points and zeros of P'_%d by Newton's method",
    "clenshaw_curtis": "%d-point Clenshaw-Curtis rule: extrema of the Chebyshev polynomial T_%d, weights from the closed cosine sum",
}


def lobatto(n):
    """Upper half (x >= 0, descending) of the n-point Gauss-Lobatto rule as (node, weight)."""
    m = n - 1
    half = []
    for k in range((n + 1) // 2):
        if k == 0:
            x = arb(1)
        elif 2 * k == m:
            x = arb(0)
        else:
            # P'_m is a multiple of the Jacobi polynomial P^(1,1)_{m-1}
            x = arb(math.cos(math.pi * (k + 0.25) / m - 3 / (8 * m * math.pi * (k + 0.25))))
            for _ in range(10):
                p = arb.jacobi_p(x, m - 1, 1, 1)
                dp = arb(m + 2) / 2 * arb.jacobi_p(x, m - 2, 2, 2)
                x = (x - p / dp).mid()
        value = arb.legendre_p(x, m)
        half.append((x, arb(2) / (n * m * value * value)))
    return half


def clenshaw_curtis(n):
    """Upper half (x >= 0, descending) of the n-point Clenshaw-Curtis rule as (node, weight)."""
    m = n - 1
    if m == 1:
        return [(arb(1), arb(1))]
    half = []
    for k in range(m // 2 + 1):
        s = arb(1)
        for j in range(1, m // 2 + 1):
            b = 1 if 2 * j == m else 2
            s -= arb(b) / (4 * j * j - 1) * arb.cos_pi(arb(2 * j * k) / m)
        c = 1 if k == 0 else 2
        half.append((arb.cos_pi(arb(k) / m), s * c / m))
    return half


def degree(family, n):
    if family == "gauss_lobatto":
        return 2 * n - 3
    return 1 if n == 2 else n


def node_counts(family):
    """Smallest set of node counts whose rules cover every degree up to MAX_DEGREE."""
    if family == "gauss_lobatto":
        return range(2, (MAX_DEGREE + 4) // 2 + 1)
    return [2] + list(range(3, MAX_DEGREE + 2, 2))


def rule_dict(family, n):
    ctx.prec = PREC
    half = lobatto(n) if family == "gauss_lobatto" else clenshaw_curtis(n)
    up = [(float(x), float(w)) for x, w in half]
    if n % 2:
        up[-1] = (0.0, up[-1][1])
    rows = [(0.0 - x, w) for x, w in up] + [(x, w) for x, w in reversed(up[:n // 2])]
    nodes = [x for x, _ in rows]
    if any(a >= b for a, b in zip(nodes, nodes[1:])) or len(rows) != n:
        raise ArithmeticError("%s %d: the nodes are not distinct" % (family, n))
    deg = degree(family, n)
    return {
        "id": "CA-C1-%02d-%d-PI-%s" % (deg, n, TAG[family]),
        "family": family,
        "domain": "interval",
        "dimension": 1,
        "degree": deg,
        "points": n,
        "quality": "PI",
        "symmetry": "full",
        "origin": "literature",
        "method": (METHOD[family] % (n, n - 1)) + "; %d-bit ball arithmetic, rounded to double precision" % PREC,
        "author": AUTHOR[family],
        "reproduce": {"script": "code/lobatto_clenshaw_curtis.py", "seed": None,
                      "command": "python code/lobatto_clenshaw_curtis.py --family %s --nodes %d" % (family, n)},
        "status": "proven",
        "nodes": [[x] for x in nodes],
        "weights": [w for _, w in rows],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=sorted(TAG), help="default: both families")
    ap.add_argument("--nodes", type=int, help="one node count (default: all up to degree %d)" % MAX_DEGREE)
    ap.add_argument("--out", help="output directory (default: rules/literature/1d/<year-labelled-family>/interval)")
    args = ap.parse_args()
    for family in [args.family] if args.family else sorted(TAG):
        from rule_paths import domain_directory
        out = args.out or str(domain_directory(os.path.join(HERE, "..", "rules"), family, "interval"))
        os.makedirs(out, exist_ok=True)
        for n in [args.nodes] if args.nodes else node_counts(family):
            if n < 2 or (family == "clenshaw_curtis" and n > 2 and n % 2 == 0):
                ap.error("%s needs %s nodes" % (family, "2 or an odd number of" if family == "clenshaw_curtis" else "at least 2"))
            rule = rule_dict(family, n)
            with open(os.path.join(out, rule["id"] + ".json"), "w", encoding="utf8", newline="\n") as fh:
                fh.write(dumps_rule(rule))


if __name__ == "__main__":
    main()
