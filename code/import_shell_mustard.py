"""Product rules of Mustard (1964) for the spherical shell 1/2 <= |x| <= 1 (domain shell), computed from his theorem.

D. Mustard, Numerical integration over the n-dimensional spherical shell, Math. Comp. 18 (1964) 578-589, for n = 3:
    precision 4m + 3 (m = 0: degree 3, m = 1: degree 7) with the product of
      * the radial Gauss rule with m + 1 nodes for the weight r^2 dr on [R, 1] (R = 1/2): in t = r^2 the zeros of the
        orthogonal polynomial Q_{m+1}(t) for the weight t^(1/2) on [R^2, 1] (Mustard Table II; for n = 3 and m = 1 the
        table refers to Peirce 1957, so the rule is computed from the defining orthogonality conditions),
      * the Gauss-Legendre rule with 2m + 2 nodes in z = cos(phi) (Table I, n = 3), and
      * 4m + 4 equally spaced azimuths 2 pi g / (4m + 4).
The nodes and weights are computed with 60 digits and rounded to double precision, nothing is moved or changed.

    python code/import_shell_mustard.py --out DIR
"""
import argparse
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from flint import arb, ctx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual, VOL
from rule_io import dumps_rule
import shell_proof

ctx.dps = 60
SOURCE = "D. Mustard, Numerical integration over the n-dimensional spherical shell, Math. Comp. 18 (1964) 578-589, "


def radial_rule(count):
    """Nodes r_j and weights c_j (of r^2 dr on [1/2, 1]) of the Gauss rule with count nodes, in arb."""
    coeff = shell_proof.orthogonal_poly(count)
    guess = sorted(np.roots([float(c) for c in reversed(coeff)]).real)
    cf = [arb(c.numerator) / c.denominator for c in coeff]
    ts = []
    for g in guess:                      # Newton polish in 60 digits
        t = arb(float(g))
        for _ in range(8):
            p = sum((c * t ** i for i, c in enumerate(cf)), arb(0))
            dp = sum((i * c * t ** (i - 1) for i, c in enumerate(cf) if i), arb(0))
            t = t - p / dp
        ts.append(t)
    I = [arb(shell_proof.moment(s).numerator) / shell_proof.moment(s).denominator for s in range(count)]
    out = []
    for j, tj in enumerate(ts):
        poly, den = [arb(1)], arb(1)
        for k, tk in enumerate(ts):
            if k != j:
                new = [arb(0)] * (len(poly) + 1)
                for i, a in enumerate(poly):
                    new[i + 1] += a
                    new[i] -= a * tk
                poly, den = new, den * (tj - tk)
        out.append((tj.sqrt(), sum((a * I[s] for s, a in enumerate(poly)), arb(0)) / den))
    return out


def rule(m):
    degree = 4 * m + 3
    radial = radial_rule(m + 1)
    pairs = [arb.legendre_p_root(2 * m + 2, k, weight=True) for k in range(2 * m + 2)]
    naz = 4 * m + 4
    X, W = [], []
    for r, c in radial:
        for z, bz in pairs:
            s = (1 - z * z).sqrt()
            for g in range(1, naz + 1):
                a = 2 * arb.pi() * g / naz
                X.append([0.0 if abs(float(v)) < 1e-30 else float(v) for v in (r * s * a.cos(), r * s * a.sin(), r * z)])
                W.append(float(c * bz * 2 * arb.pi() / naz))
    return degree, np.array(X), np.array(W)


def rules():
    for m in (0, 1):
        degree, X, W = rule(m)
        res = moment_residual("shell", degree, X, W)
        if not (res < 1e-11 and W.min() > 0 and margin("shell", X) > 0 and abs(W.sum() / VOL["shell"] - 1) < 1e-13):
            raise ValueError("degree %d: residual %.2e" % (degree, res))
        sym = rule_symmetry_key(dict(domain="shell", nodes=X, weights=W))
        yield dict(id="CA-H3-%02d-%d-PI-MU" % (degree, len(W)), family="mustard_1964", domain="shell", dimension=3,
                   degree=degree, points=len(W), quality="PI", origin="literature", symmetry=sym, author="Mustard",
                   source=SOURCE + "Theorem and Tables I, II, n = 3, m = %d (inner radius 1/2, outer radius 1)" % m,
                   method="Nodes and weights computed from the theorem (60 digits, rounded to double precision); imported by code/import_shell_mustard.py.",
                   nodes=X.tolist(), weights=W.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for r in rules():
        path = a.out / (r["id"] + ".json")
        path.write_text(dumps_rule(r), encoding="utf8")
        print(path, r["symmetry"], r["points"])


if __name__ == "__main__":
    main()
