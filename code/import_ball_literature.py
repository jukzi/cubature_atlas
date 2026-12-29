"""Spherical product rules on the unit ball B^3 (start rules of the search, not stored in the atlas; they have about 1.7 to 2 times the expected node count C(n+3,3)/4) (volume 4 pi / 3): Lebedev rules on the spheres times a radial Gauss-Jacobi rule.

The ball rule of the degree n has the nodes rho_j u_i and the weights omega_j v_i.  (u_i, v_i) is a Lebedev-Laikov rule
(positive weights, octahedral symmetry with inversion) on the unit sphere, taken unchanged from SciPy's
`scipy.integrate.lebedev_rule`; (rho_j, omega_j) is the Gauss-Jacobi rule with the weight r^2 on [0, 1] with m = floor((floor(n / 2)
+ 2) / 2) nodes (the Gauss rule with the weight t^(1/2) on [0, 1] in t = r^2, exact for t^k, k < 2m), computed with Arb at 60 digits.

    python code/import_ball_literature.py --out DIR [--max-degree 59]      (uses python-flint for the radial rule)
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
    from flint import arb, fmpq, fmpq_poly, ctx
    from arb_helpers import real_roots
    # For rational Jacobi parameters, form the exact polynomial and isolate
    # its real roots. This avoids numerical differentiation and uncertified
    # iterative root selection; final radial values are rounded once.
    def binomial(a, k):
        v = fmpq(1)
        for j in range(k):
            v *= (a-j)/(j+1)
        return v
    a, b = fmpq(1,2), fmpq(0)
    xm, xp = fmpq_poly([-1,1]), fmpq_poly([1,1])
    polynomial=sum(binomial(m+a,j)*binomial(m+b,m-j)*xm**(m-j)*xp**j
                   for j in range(m+1))/(2**m)
    with ctx.workdps(60):
        ys=real_roots(polynomial.coeffs()[::-1])[::-1]
        rho, om = [], []
        for y in ys:
            dp=(m+arb(a)+arb(b)+1)/2*y.jacobi_p(m-1,arb(a+1),arb(b+1))
            rho.append(((1-y)/2).sqrt())
            om.append(1/(2*(1-y*y)*dp*dp))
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
