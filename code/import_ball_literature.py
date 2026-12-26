"""Spherical product rules on the unit ball B^3 (start rules of the search, not stored in the atlas; they have about 1.7 to 2 times the expected node count C(n+3,3)/4) (volume 4 pi / 3): Lebedev rules on the spheres times a radial Gauss-Jacobi rule.

The ball rule of the degree n has the nodes rho_j u_i and the weights omega_j v_i.  (u_i, v_i) is a Lebedev-Laikov rule
(positive weights, octahedral symmetry with inversion) on the unit sphere, taken unchanged from SciPy's
`scipy.integrate.lebedev_rule`; (rho_j, omega_j) is the Gauss-Jacobi rule with the weight r^2 on [0, 1] with m = floor((floor(n / 2)
+ 2) / 2) nodes (the Gauss rule with the weight t^(1/2) on [0, 1] in t = r^2, exact for t^k, k < 2m), computed with mpmath at 60 digits.

    python code/import_ball_literature.py --out DIR [--max-degree 59]      (needs mpmath for the radial rule)
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual
from rule_io import dumps_rule

VOLUME = 4.0 * math.pi / 3.0


def radial_rule(m):
    """Nodes rho_j (ascending) and weights omega_j of the m-point rule for the weight r^2 on [0, 1], sum omega = 1 / 3."""
    import mpmath
    mpmath.mp.dps = 60
    # zeros of P_m^(1/2, 0)(y), y = 1 - 2 t, by Newton from the Chebyshev-like start, weights omega = 1 / (2 (1 - y^2) P'(y)^2)
    a, b = mpmath.mpf(1) / 2, mpmath.mpf(0)
    f = lambda y: mpmath.jacobi(m, a, b, y)
    df = lambda y: mpmath.diff(f, y)
    ys = []
    for k in range(1, m + 1):
        y = mpmath.cos(mpmath.pi * (k - mpmath.mpf(1) / 4) / (m + mpmath.mpf(1) / 2))
        for _ in range(60):
            step = f(y) / (m + a + b + 1) * 2 / mpmath.jacobi(m - 1, a + 1, b + 1, y)
            y -= step
            if abs(step) < mpmath.mpf(10) ** -55:
                break
        ys.append(y)
    ys.sort(reverse=True)           # t = (1 - y) / 2 ascending
    rho, om = [], []
    for y in ys:
        dp = (m + a + b + 1) / 2 * mpmath.jacobi(m - 1, a + 1, b + 1, y)
        rho.append(mpmath.sqrt((1 - y) / 2))
        om.append(1 / (2 * (1 - y * y) * dp * dp))
    return np.array([float(v) for v in rho]), np.array([float(v) for v in om])


def rules(max_degree):
    from scipy.integrate import lebedev_rule
    import scipy
    for order in range(1, max_degree + 1):
        try:
            U, V = lebedev_rule(order)
        except Exception:
            continue
        U = np.asarray(U, dtype=float).T
        V = np.asarray(V, dtype=float)
        if V.min() <= 0:
            continue
        m = (order // 2 + 2) // 2
        rho, om = radial_rule(m)
        X = np.concatenate([r * U for r in rho])
        W = np.concatenate([o * V for o in om])
        res = moment_residual("ball", order, X, W)
        if not (res < 1e-11 and margin("ball", X) > 0):
            raise ValueError("degree %d: residual %.2e" % (order, res))
        sym = rule_symmetry_key(dict(domain="ball", nodes=X, weights=W))
        yield dict(id="CA-B3-%02d-%d-PI-LGJ" % (order, len(W)), family="lebedev_gauss_jacobi", domain="ball", dimension=3,
                   degree=order, points=len(W), quality="PI", origin="found", symmetry=sym,
                   author="Lebedev, Laikov; Gauss, Jacobi",
                   source="V. I. Lebedev and D. N. Laikov, A quadrature formula for the sphere of the 131st algebraic order of accuracy, Doklady Mathematics 59(3) (1999) 477-481, times a radial Gauss-Jacobi rule (weight r^2)",
                   method="Product of the Lebedev-Laikov sphere rule of order %d (scipy.integrate.lebedev_rule, SciPy %s, unchanged) and the %d-point radial Gauss-Jacobi rule with the weight r^2 on [0, 1]; imported by code/import_ball_literature.py." % (order, scipy.__version__, m),
                   nodes=X.tolist(), weights=W.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-degree", type=int, default=59)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for r in rules(a.max_degree):
        path = a.out / (r["id"] + ".json")
        path.write_text(dumps_rule(r), encoding="utf8")
        print(path, r["symmetry"], r["points"])


if __name__ == "__main__":
    main()
