"""patterson_rules: Patterson's nested quadrature rules on [-1, 1], recomputed from the defining conditions with ball arithmetic (python-flint).

Patterson (1968) extends a rule whose nodes are the zeros of p (degree m) by m + 1 new nodes, the zeros of the Stieltjes polynomial q of degree m + 1 with
    integral over [-1, 1] of p(x) q(x) x^k dx = 0,  k = 0..m.
The union has 2m + 1 nodes and is exact for degree 3m + 2. Starting from the single node 0 (m = 1) the sequence 1, 3, 7, 15, 31, 63, 127, 255, 511 nodes
has the degrees 1, 5, 11, 23, 47, 95, 191, 383, 767. All nodes lie inside, all weights are positive.
Nothing is tuned: q is the solution of the linear system above (in the Legendre basis, integrals by Gauss-Legendre rules of sufficient order), the new
nodes are the zeros of q (one in each interval between neighbouring old nodes and between the old nodes and the ends), the weights are the integrals of
the Lagrange polynomials. All steps run with 1500 bit precision; the result is rounded to double precision.

Usage: python code/patterson_rules.py --out rules/literature/1d/patterson_1968/interval [--max-nodes 511]
"""
import argparse
import os
import sys

from flint import arb, arb_mat, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_io import dumps_rule

PREC = 1500


def gauss_legendre(count):
    """Gauss-Legendre nodes and weights on [-1, 1] as arb values."""
    nodes = []
    weights = []
    for k in range(count):
        x, w = arb.legendre_p_root(count, k, weight=True)
        nodes.append(x)
        weights.append(w)
    return nodes, weights


def legendre_table(x, top):
    """P_0(x) ... P_top(x) by the three-term recurrence."""
    values = [arb(1), x]
    for j in range(1, top):
        values.append(((2 * j + 1) * x * values[j] - j * values[j - 1]) / (j + 1))
    return values[: top + 1]


def stieltjes_coefficients(nodes):
    """Legendre coefficients c_0..c_{m+1} (c_{m+1} = 1) of q with integral p q x^k = 0 for k = 0..m, p = prod (x - nodes)."""
    m = len(nodes)
    count = (3 * m + 2) // 2 + 1
    gx, gw = gauss_legendre(count)
    tables = []
    pvals = []
    for x in gx:
        tables.append(legendre_table(x, m + 1))
        prod = arb(1)
        for node in nodes:
            prod *= x - node
        pvals.append(prod)
    # A[k][j] = integral of p P_k P_j
    left = arb_mat(m + 1, count)
    right = arb_mat(count, m + 2)
    for g in range(count):
        for k in range(m + 1):
            left[k, g] = tables[g][k] * gw[g] * pvals[g]
        for j in range(m + 2):
            right[g, j] = tables[g][j]
    full = left * right
    system = arb_mat(m + 1, m + 1)
    rhs = arb_mat(m + 1, 1)
    for k in range(m + 1):
        for j in range(m + 1):
            system[k, j] = full[k, j]
        rhs[k, 0] = -full[k, m + 1]
    sol = system.solve(rhs)
    coeffs = [sol[j, 0] for j in range(m + 1)] + [arb(1)]
    return coeffs


def evaluate(coeffs, x):
    """q(x) and q'(x) for q = sum c_j P_j."""
    top = len(coeffs) - 1
    p0 = arb(1)
    p1 = x
    d0 = arb(0)
    d1 = arb(1)
    value = coeffs[0] * p0 + (coeffs[1] * p1 if top >= 1 else 0)
    deriv = coeffs[1] * d1 if top >= 1 else arb(0)
    for j in range(1, top):
        p2 = ((2 * j + 1) * x * p1 - j * p0) / (j + 1)
        d2 = ((2 * j + 1) * (p1 + x * d1) - j * d0) / (j + 1)
        value += coeffs[j + 1] * p2
        deriv += coeffs[j + 1] * d2
        p0, p1 = p1, p2
        d0, d1 = d1, d2
    return value, deriv


def zeros_between(coeffs, brackets):
    """The zero of q in each bracket (a, b): bisection to about 30 bits, then Newton to full precision."""
    roots = []
    for a, b in brackets:
        lo = arb(a)
        hi = arb(b)
        flo = evaluate(coeffs, lo)[0].mid()
        for _ in range(40):
            mid = (lo + hi) / 2
            fm = evaluate(coeffs, mid)[0].mid()
            if (fm > 0) == (flo > 0):
                lo = mid
                flo = fm
            else:
                hi = mid
        x = ((lo + hi) / 2).mid()
        for _ in range(14):
            value, deriv = evaluate(coeffs, x)
            x = (x - value / deriv).mid()
        roots.append(x)
    return roots


def lagrange_weights(nodes):
    """Integrals of the Lagrange basis polynomials over [-1, 1] for symmetric nodes (half computed, the rest mirrored)."""
    n = len(nodes)
    gx, gw = gauss_legendre(n // 2 + 1)
    weights = [None] * n
    for i in range((n + 1) // 2):
        total = arb(0)
        for x, w in zip(gx, gw):
            term = w
            for k in range(n):
                if k != i:
                    term *= (x - nodes[k]) / (nodes[i] - nodes[k])
            total += term
        weights[i] = total
        weights[n - 1 - i] = total
    return weights


def patterson_sequence(max_nodes):
    ctx.prec = PREC
    nodes = [arb(0)]
    result = [list(nodes)]
    while 2 * len(nodes) + 1 <= max_nodes:
        coeffs = stieltjes_coefficients(nodes)
        ordered = sorted(nodes, key=lambda v: float(v))
        edges = [arb(-1)] + ordered + [arb(1)]
        brackets = list(zip(edges[:-1], edges[1:]))
        new = zeros_between(coeffs, brackets)
        nodes = sorted(ordered + new, key=lambda v: float(v))
        result.append(list(nodes))
        print("nodes", len(nodes), file=sys.stderr, flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-nodes", type=int, default=511)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for nodes in patterson_sequence(args.max_nodes):
        n = len(nodes)
        degree = 1 if n == 1 else (3 * (n - 1) // 2 + 2)
        weights = lagrange_weights(nodes)
        if any(float(w) <= 0 for w in weights) or any(abs(float(x)) >= 1 for x in nodes):
            raise SystemExit("rule with %d nodes is not PI" % n)
        rule = {
            "id": "CA-C1-%02d-%d-PI-PA" % (degree, n),
            "family": "patterson_1968",
            "domain": "interval",
            "dimension": 1,
            "degree": degree,
            "points": n,
            "quality": "PI",
            "origin": "literature",
            "method": "Patterson's nested extension of Gauss-Legendre rules, recomputed from the defining orthogonality conditions with 1500 bit ball arithmetic and rounded to double precision",
            "author": "T. N. L. Patterson",
            "source": "T. N. L. Patterson: The optimum addition of points to quadrature formulae. Math. Comp. 22 (1968) 847-856.",
            "reproduce": {"script": "code/patterson_rules.py", "seed": None, "command": "python code/patterson_rules.py --out rules/literature/1d/patterson_1968/interval"},
            "status": "unproven",
            "nodes": [[float(x), float(w)] for x, w in zip(nodes, weights)],
        }
        rule["weights"] = [row[1] for row in rule["nodes"]]
        rule["nodes"] = [[row[0]] for row in rule["nodes"]]
        path = os.path.join(args.out, rule["id"] + ".json")
        with open(path, "w", encoding="utf8") as fh:
            fh.write(dumps_rule(rule))
        print("wrote", path, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
