"""Degree 3 rules of Stroud (1961) for the cylinder (disk x interval) and the cone, computed from his constructions.

A. H. Stroud, Numerical integration formulas of degree 3 for product regions and cones, Math. Comp. 15 (1961) 143-150.
Atlas domains: cylinder x^2 + y^2 <= 1, |z| <= 1 (product of the disk and the interval [-1, 1]) and the cone
x^2 + y^2 <= z^2, 0 <= z <= 1 (apex at the origin, base radius 1). The paper places the vertex of a cone at (1, 0, 0) and the
base in x1 = 0; the atlas coordinates are z = 1 - x1 (an affine map, nodes and weights are not otherwise changed).

Product region (section 2), base rules: disk with the four points (+-r, 0), (0, +-r) and the interval with Simpson's rule
(contains the origin) or the two-point Gauss rule.
  * 6 points (2r + q - 1 points of section 2): +-v_i with weights b, and the axis points (0, 0, +-1); positive weights.
  * 7 points (p + q + 1 points, formula (3)): the origin with the negative weight -R(1), the four disk points and the two Gauss points.
Cone (section 3, n = 3, base the unit disk with the same four points):
  * 7 points, formula (5): (eta, gamma v_i) with weight alpha a_i, three axis points (xi_j, 0, 0), xi_3 = 1/(n+3) with the
    negative weight -(n+3)^2/(n+2)^3 B(1); xi_1, xi_2 as printed, the weights follow from the moment equations of the paper.
  * 8 points, 2p points of Hammer-Marlowe-Stroud (1956) quoted in the paper: (xi_j, (1 - xi_j) v_i) with weights b_j' a_i,
    where xi_j are the nodes of the two-point Gauss rule for the weight (1 - t)^2 on [0, 1].
Nodes and weights are computed with 60 digits and rounded to double precision.

    python code/import_stroud_1961.py --out DIR
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from fractions import Fraction
from math import factorial

from flint import arb, ctx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual, VOL
from rule_io import dumps_rule

ctx.dps = 60
pi = arb.pi()


def mpf(x):
    return arb(Fraction(x).numerator) / Fraction(x).denominator


def sqrt(x):
    return arb(x).sqrt()


def frac(f):
    return arb(f.numerator) / f.denominator
SOURCE = "A. H. Stroud, Numerical integration formulas of degree 3 for product regions and cones, Math. Comp. 15 (1961) 143-150, "
ID = {"cylinder": "Y3", "cone": "K3"}


def cylinder6():
    # disk: R(1) = pi, R(x^2) = pi/4; interval [-1, 1]: Simpson a = (1/3, 4/3, 1/3); orthogonal vectors with 2 b |v|^2 = R(x^2) R_s(1)
    b = pi / 3
    r = sqrt(mpf(Fraction(3, 4)))
    pts = [(r, 0, 0), (-r, 0, 0), (0, r, 0), (0, -r, 0), (0, 0, 1), (0, 0, -1)]
    return pts, [b] * 6, "Section 2, product rule with 2r + q - 1 = 6 points (disk, Simpson); r = sqrt(3)/2, weights pi/3"


def cylinder7():
    r = sqrt(mpf(Fraction(1, 2)))
    g = 1 / sqrt(mpf(3))
    pts = [(0, 0, 0), (r, 0, 0), (-r, 0, 0), (0, r, 0), (0, -r, 0), (0, 0, g), (0, 0, -g)]
    w = [-2 * pi] + [pi / 2] * 4 + [pi] * 2
    return pts, w, "Section 2, formula (3) with p + q + 1 = 7 points (disk 4 points, Gauss 2 points, origin with weight -R(1))"


def cone_axis(n=3):
    s = sqrt(mpf(2 * (n + 1) * (n + 2)))
    xi1 = (2 * (n + 2) + s) / ((n + 2) * (n + 3))
    xi2 = (2 * (n + 2) - s) / ((n + 2) * (n + 3))
    return xi1, xi2


def cone7():
    n = 3
    B = pi
    alpha = mpf(Fraction((n + 3) ** 2, (n + 2) ** 3))  # from [x_i x_j] and [x_i x_j x_k]: alpha gamma^2 = 1/(n+2)
    gamma = mpf(Fraction(n + 2, n + 3))
    eta = mpf(Fraction(1, n + 3))
    xi1, xi2 = cone_axis()
    xi3 = eta
    b3 = -alpha * B
    # moment equations [x1^beta], beta = 0, 1 give b1, b2; beta = 2, 3 are checked (consistent by the paper)
    rhs = [frac(Fraction(factorial(k) * factorial(n - 1), factorial(n + k))) * B - alpha * eta ** k * B - b3 * xi3 ** k for k in range(4)]
    b1 = (rhs[1] - xi2 * rhs[0]) / (xi1 - xi2)
    b2 = (xi1 * rhs[0] - rhs[1]) / (xi1 - xi2)
    for k in range(4):
        assert abs(float(b1 * xi1 ** k + b2 * xi2 ** k - rhs[k])) < 1e-40
    v = sqrt(mpf(Fraction(1, 2)))
    base = [(v, 0), (-v, 0), (0, v), (0, -v)]
    pts, w = [], []
    for (x, y) in base:
        z = 1 - eta
        pts.append((gamma * x, gamma * y, z))
        w.append(alpha * pi / 4)
    for xi, b in ((xi1, b1), (xi2, b2), (xi3, b3)):
        pts.append((0, 0, 1 - xi))
        w.append(b)
    return pts, w, "Section 3, formula (5) with n = 3 and p = 4 (p + 3 = 7 points); z = 1 - x1"


def cone8():
    xi1, xi2 = cone_axis()
    m = [frac(Fraction(factorial(k) * 2, factorial(3 + k))) for k in range(2)]
    b1 = (m[1] - xi2 * m[0]) / (xi1 - xi2)
    b2 = (xi1 * m[0] - m[1]) / (xi1 - xi2)
    v = sqrt(mpf(Fraction(1, 2)))
    pts, w = [], []
    for xi, b in ((xi1, b1), (xi2, b2)):
        z = 1 - xi
        for (x, y) in [(v, 0), (-v, 0), (0, v), (0, -v)]:
            pts.append((z * x, z * y, z))
            w.append(b * pi / 4)
    return pts, w, "Section 3, the 2p = 8 points (xi_j, (1 - xi_j) v_i) with weights b_j' a_i (Hammer, Marlowe, Stroud 1956); z = 1 - x1"


def rules():
    for dom, make in (("cylinder", cylinder6), ("cylinder", cylinder7), ("cone", cone7), ("cone", cone8)):
        pts, w, how = make()
        X = np.array([[0.0 if abs(float(c)) < 1e-30 else float(c) for c in p] for p in pts])
        W = np.array([float(c) for c in w])
        res = moment_residual(dom, 3, X, W)
        if not (res < 1e-12 and margin(dom, X) >= -1e-12 and abs(W.sum() / VOL[dom] - 1) < 1e-13):
            raise ValueError("%s %d points: residual %.2e" % (dom, len(W), res))
        q = ("P" if W.min() > 0 else "N") + "I"
        sym = rule_symmetry_key(dict(domain=dom, nodes=X, weights=W))
        yield dict(id="CA-%s-03-%d-%s-ST61" % (ID[dom], len(W), q), family="stroud_1961", domain=dom, dimension=3, degree=3,
                   points=len(W), quality=q, origin="literature", symmetry=sym, author="Stroud",
                   source=SOURCE + how,
                   method="Nodes and weights computed from the construction of the paper (60 digits, rounded to double precision); imported by code/import_stroud_1961.py.",
                   nodes=X.tolist(), weights=W.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for r in rules():
        path = a.out / (r["id"] + ".json")
        path.write_text(dumps_rule(r), encoding="utf8")
        print(path, r["symmetry"], r["points"], min(r["weights"]))


if __name__ == "__main__":
    main()
