"""gauss_kronrod_rules: Gauss-Kronrod quadrature rules K_{2m+1} on [-1, 1], computed with ball arithmetic (python-flint).

Kronrod (1964, 1965) extends the m-point Gauss-Legendre rule G_m (zeros of the Legendre polynomial P_m) by m + 1 new
nodes, the zeros of the Stieltjes polynomial E_{m+1} of degree m + 1 defined by
    integral over [-1, 1] of P_m(x) E_{m+1}(x) x^k dx = 0,  k = 0..m.
For the Legendre weight on [-1, 1], all m + 1 new nodes are real, simple, strictly inside (-1, 1), and strictly
interlace the m Gauss-Legendre nodes; all 2m + 1 weights are strictly positive. By symmetry, the resulting rule
K_{2m+1} has exact polynomial degree 3m + 1 for even m and 3m + 2 for odd m (equivalently 3m + 1 + (m % 2)).

The Stieltjes polynomial is solved directly from the orthogonality system in the Legendre basis using exact
Gauss-Legendre quadrature in high-precision ball arithmetic (python-flint), its zeros are isolated in the
interlacing brackets and refined by Newton's method, and the symmetric weights are obtained by solving the even
Legendre moment system. Laurie's (1997) five-term recurrence for the symmetric tridiagonal Jacobi-Kronrod matrix
is also provided for independent verification.

Usage:
    python code/gauss_kronrod_rules.py --out rules/literature/1d/gauss_kronrod_1964/interval
    python code/gauss_kronrod_rules.py --out rules/literature/1d/gauss_kronrod_1964/interval --orders 1,2,3,7,10,15,20,25,30
"""
import argparse
import os
import sys

from flint import arb, arb_mat, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_io import dumps_rule

PREC = 1000
DEFAULT_ORDERS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50)


def exact_degree(m):
    """Exact polynomial degree of the (2m + 1)-point Gauss-Kronrod rule on [-1, 1]."""
    return 3 * m + 1 + (m % 2)


def gauss_legendre(count):
    """Sorted Gauss-Legendre nodes and weights on [-1, 1] as arb values."""
    pairs = []
    for k in range(count):
        x, w = arb.legendre_p_root(count, k, weight=True)
        pairs.append((x, w))
    pairs.sort(key=lambda item: float(item[0]))
    nodes = [item[0] for item in pairs]
    weights = [item[1] for item in pairs]
    return nodes, weights


def legendre_table(x, top):
    """Values P_0(x), ..., P_top(x) via the three-term recurrence."""
    values = [arb(1)]
    if top >= 1:
        values.append(x)
    for j in range(1, top):
        nxt = ((2 * j + 1) * x * values[j] - j * values[j - 1]) / (j + 1)
        values.append(nxt)
    return values


def stieltjes_coefficients(m):
    """Legendre coefficients c_0..c_{m+1} (c_{m+1} = 1) of E_{m+1} orthogonal to P_m on [-1, 1]."""
    # P_m * E_{m+1} is odd, so E_{m+1} only has Legendre indices with the same parity as m + 1,
    # and the orthogonality integrals are nontrivial only for odd test degrees k <= m.
    unknown_idx = list(range((m + 1) % 2, m + 1, 2))
    test_idx = list(range(1, m + 1, 2))
    dim = len(unknown_idx)
    if dim == 0:
        return [arb(0)] * (m + 1) + [arb(1)]
    # Exact integration for degree up to 3m + 1 requires ceil((3m + 2) / 2) Gauss-Legendre nodes.
    quad_n = (3 * m + 2) // 2 + 1
    gx, gw = gauss_legendre(quad_n)
    tables = []
    for x in gx:
        tables.append(legendre_table(x, m + 1))
    left = arb_mat(dim, quad_n)
    right = arb_mat(quad_n, dim + 1)
    for g in range(quad_n):
        pm_w = tables[g][m] * gw[g]
        for row, k in enumerate(test_idx):
            left[row, g] = tables[g][k] * pm_w
        for col, j in enumerate(unknown_idx):
            right[g, col] = tables[g][j]
        right[g, dim] = tables[g][m + 1]
    full = left * right
    system = arb_mat(dim, dim)
    rhs = arb_mat(dim, 1)
    for row in range(dim):
        for col in range(dim):
            system[row, col] = full[row, col]
        rhs[row, 0] = -full[row, dim]
    sol = system.solve(rhs)
    coeffs = [arb(0)] * (m + 2)
    for col, j in enumerate(unknown_idx):
        coeffs[j] = sol[col, 0]
    coeffs[m + 1] = arb(1)
    return coeffs


def evaluate_legendre_series(coeffs, x):
    """Evaluate q(x) and q'(x) for q(x) = sum_j coeffs[j] P_j(x)."""
    top = len(coeffs) - 1
    p0 = arb(1)
    p1 = x
    d0 = arb(0)
    d1 = arb(1)
    value = coeffs[0] * p0
    deriv = arb(0)
    if top >= 1:
        value += coeffs[1] * p1
        deriv += coeffs[1] * d1
    for j in range(1, top):
        p2 = ((2 * j + 1) * x * p1 - j * p0) / (j + 1)
        d2 = ((2 * j + 1) * (p1 + x * d1) - j * d0) / (j + 1)
        value += coeffs[j + 1] * p2
        deriv += coeffs[j + 1] * d2
        p0 = p1
        p1 = p2
        d0 = d1
        d1 = d2
    return value, deriv


def find_bracketed_root(coeffs, left, right):
    """Locate the unique root of q in (left, right) by bisection followed by Newton refinement."""
    lo = arb(left)
    hi = arb(right)
    flo = evaluate_legendre_series(coeffs, lo)[0].mid()
    for _ in range(45):
        mid = (lo + hi) / 2
        fm = evaluate_legendre_series(coeffs, mid)[0].mid()
        if (fm > 0) == (flo > 0):
            lo = mid
            flo = fm
        else:
            hi = mid
    x = ((lo + hi) / 2).mid()
    for _ in range(15):
        val, deriv = evaluate_legendre_series(coeffs, x)
        x = (x - val / deriv).mid()
    return x


def symmetric_weights(nodes):
    """Compute weights for symmetric sorted nodes (2m + 1 points, centre at 0) from even Legendre moments."""
    n = len(nodes)
    m = (n - 1) // 2
    pos = nodes[m + 1:]
    system = arb_mat(m + 1, m + 1)
    rhs = arb_mat(m + 1, 1)
    center_vals = legendre_table(arb(0), 2 * m)
    pos_tables = [legendre_table(x, 2 * m) for x in pos]
    for row in range(m + 1):
        deg = 2 * row
        system[row, 0] = center_vals[deg]
        for col in range(m):
            system[row, col + 1] = 2 * pos_tables[col][deg]
        rhs[row, 0] = arb(2) if row == 0 else arb(0)
    sol = system.solve(rhs)
    weights = [None] * n
    weights[m] = sol[0, 0]
    for idx in range(m):
        w = sol[idx + 1, 0]
        weights[m + 1 + idx] = w
        weights[m - 1 - idx] = w
    return weights


def laurie_jacobi_kronrod(m, prec=PREC):
    """Subdiagonal squared entries b_1..b_{2m} of Laurie's (1997) Jacobi-Kronrod matrix for Legendre weight.

    Returns a list b of length 2m + 1 where b[0] = 2 (total mass) and b[k] (1 <= k <= 2m) are the
    squared off-diagonal entries of the symmetric tridiagonal matrix J_{2m+1} (zero diagonal).
    """
    ctx.prec = prec
    # Legendre monic recurrence coefficients: beta_k = k^2 / (4 k^2 - 1) for k >= 1, beta_0 = 0.
    beta = [arb(0)] + [arb(k * k) / arb(4 * k * k - 1) for k in range(1, 2 * m + 1)]
    b = [arb(0)] * (2 * m + 1)
    b[0] = arb(2)
    m_known = (3 * m + 1) // 2
    for k in range(1, m_known + 1):
        b[k] = beta[k]
    # Bottom-right m x m block B has off-diagonals bt[k] = b[m + 1 + k] (k = 1..m-1) and matches
    # the spectrum of J_m (characteristic polynomial P_m). The mixed moments sig[k][l] = <q_k, pi_l>
    # satisfy sig[k + 1][l] + bt[k] sig[k - 1][l] = sig[k][l + 1] + beta[l] sig[k][l - 1]
    # with sig[r][r] = bt[r] sig[r - 1][r - 1] and sig[k][m] = 0 for all k < m.
    r_known = (m - 1) // 2
    bt = [arb(0)] * m
    for k in range(1, r_known + 1):
        bt[k] = b[m + 1 + k]
    sig = [[arb(0)] * (m + 1) for _ in range(m + 1)]
    sig[0][0] = arb(1)
    for r in range(1, r_known + 1):
        sig[r][r] = bt[r] * sig[r - 1][r - 1]
        for k in range(r - 1, -1, -1):
            l_idx = 2 * r - 1 - k
            left_term = bt[k] * sig[k - 1][l_idx] if k > 0 else arb(0)
            sig[k][l_idx + 1] = sig[k + 1][l_idx] + left_term - beta[l_idx] * sig[k][l_idx - 1]
    for r in range(r_known + 1, m):
        for k in range(2 * r - m, r):
            l_idx = 2 * r - 1 - k
            left_term = bt[k] * sig[k - 1][l_idx] if k > 0 else arb(0)
            sig[k + 1][l_idx] = sig[k][l_idx + 1] + beta[l_idx] * sig[k][l_idx - 1] - left_term
        bt[r] = sig[r][r] / sig[r - 1][r - 1]
        b[m + 1 + r] = bt[r]
    return b


def gauss_kronrod_rule(m, prec=PREC):
    """Compute the (2m + 1)-point Gauss-Kronrod nodes and weights on [-1, 1] as arb lists."""
    if m < 1:
        raise ValueError("m must be at least 1")
    ctx.prec = prec
    gx, _ = gauss_legendre(m)
    coeffs = stieltjes_coefficients(m)
    # Find the positive Stieltjes roots in the positive half brackets and mirror by symmetry.
    pos_gauss = [x for x in gx if float(x) > 0.0]
    pos_stieltjes = []
    if m % 2 == 0:
        # 0 is an exact root of E_{m+1}; positive brackets are (x_0, x_1), ..., (x_{r-1}, 1).
        for idx in range(len(pos_gauss)):
            left = pos_gauss[idx]
            right = pos_gauss[idx + 1] if idx + 1 < len(pos_gauss) else arb(1)
            pos_stieltjes.append(find_bracketed_root(coeffs, left, right))
    else:
        # 0 is an exact root of P_m; positive brackets start at (0, x_0).
        edges = [arb(0)] + pos_gauss + [arb(1)]
        for idx in range(len(edges) - 1):
            pos_stieltjes.append(find_bracketed_root(coeffs, edges[idx], edges[idx + 1]))
    pos_all = sorted(pos_gauss + pos_stieltjes, key=lambda v: float(v))
    nodes = [-x for x in reversed(pos_all)] + [arb(0)] + pos_all
    weights = symmetric_weights(nodes)
    return nodes, weights


def verify_exact_degree_arb(nodes, weights, degree):
    """Check in ball arithmetic that Legendre moments up to degree vanish and degree + 1 does not."""
    max_err = arb(0)
    top = degree + 1
    sums = [arb(0)] * (top + 1)
    for x, w in zip(nodes, weights):
        vals = legendre_table(x, top)
        for k in range(top + 1):
            sums[k] += w * vals[k]
    for k in range(degree + 1):
        target = arb(2) if k == 0 else arb(0)
        err = abs(sums[k] - target)
        if float(err) > float(max_err):
            max_err = err
    next_err = abs(sums[top])
    return float(max_err), float(next_err)


def parse_orders(text):
    """Parse a comma-separated list of positive integers m."""
    if not text:
        return list(DEFAULT_ORDERS)
    orders = []
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        val = int(item)
        if val < 1:
            raise ValueError("order m must be >= 1, got %d" % val)
        orders.append(val)
    if not orders:
        raise ValueError("empty --orders list")
    return sorted(set(orders))


def build_rule_dict(m, nodes, weights, orders_arg=None):
    """Build the Atlas rule dictionary for K_{2m+1}."""
    n = 2 * m + 1
    degree = exact_degree(m)
    cmd = "python code/gauss_kronrod_rules.py --out rules/literature/1d/gauss_kronrod_1964/interval"
    if orders_arg:
        cmd += " --orders %s" % orders_arg
    rule = {
        "id": "CA-C1-%02d-%d-PI-GK" % (degree, n),
        "family": "gauss_kronrod",
        "domain": "interval",
        "dimension": 1,
        "degree": degree,
        "points": n,
        "quality": "PI",
        "origin": "literature",
        "method": (
            "Kronrod's (2m + 1)-point extension of the m-point Gauss-Legendre rule "
            "(m = %d, G%d/K%d), computed from the defining Stieltjes orthogonality "
            "conditions with %d-bit ball arithmetic and rounded to double precision"
            % (m, m, n, PREC)
        ),
        "author": "A. S. Kronrod",
        "source": (
            "A. S. Kronrod: Integration with control of accuracy. "
            "Dokl. Akad. Nauk SSSR 154(2) (1964) 283-286; "
            "Nodes and weights of quadrature formulas, Consultants Bureau, New York (1965)."
        ),
        "reproduce": {
            "script": "code/gauss_kronrod_rules.py",
            "seed": None,
            "command": cmd,
        },
        "status": "unproven",
        "nodes": [[float(x)] for x in nodes],
        "weights": [float(w) for w in weights],
    }
    return rule


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="output directory for rule JSON files")
    ap.add_argument(
        "--orders",
        default=None,
        help="comma-separated Gauss-Legendre base orders m (default: %s)"
        % ",".join(str(m) for m in DEFAULT_ORDERS),
    )
    ap.add_argument("--prec", type=int, default=PREC, help="ball-arithmetic precision in bits")
    args = ap.parse_args()
    orders = parse_orders(args.orders)
    os.makedirs(args.out, exist_ok=True)
    for m in orders:
        nodes, weights = gauss_kronrod_rule(m, prec=args.prec)
        n = 2 * m + 1
        degree = exact_degree(m)
        if any(float(w) <= 0.0 for w in weights) or any(abs(float(x)) >= 1.0 for x in nodes):
            raise SystemExit("rule K_%d (m = %d) is not strictly PI" % (n, m))
        max_err, next_err = verify_exact_degree_arb(nodes, weights, degree)
        if max_err > 1e-100:
            raise SystemExit("rule K_%d failed high-precision exactness (err=%.2e)" % (n, max_err))
        if next_err <= 1e-100:
            raise SystemExit("rule K_%d unexpectedly exact at degree %d" % (n, degree + 1))
        rule = build_rule_dict(m, nodes, weights, orders_arg=args.orders)
        path = os.path.join(args.out, rule["id"] + ".json")
        with open(path, "w", encoding="utf8", newline="\n") as fh:
            fh.write(dumps_rule(rule))
        print(
            "wrote %s (m=%d, N=%d, deg=%d, minw=%.3e, margin=%.3e)"
            % (path, m, n, degree, min(float(w) for w in weights), 1.0 - max(abs(float(x)) for x in nodes)),
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    main()
