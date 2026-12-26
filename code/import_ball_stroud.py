"""Rules for the unit ball B^3 of Stroud (1971), computed from their closed formulas (60 digits, rounded to double precision).

    SN:5-4  n = 3: 2^(n+1) - 1 = 15 points, degree 5: the centre and fully symmetric points (a, s, s), (0, b, s), (0, 0, c)
    SN:5-6  n = 3: (n + 1) 2^n = 32 points, degree 5, equal weights
    S3:7    64 points, degree 7: product of the radial Gauss rule for the weight x^2 on [-1, 1] (4 nodes), a Chebyshev rule
            in the azimuth parameter and a 4-point Gauss-Legendre rule in z
    S3:15   512 points, degree 15: product of the 4-point radial Gauss-Jacobi rule (weight r^2 on [0, 1]), the 8-point
            Gauss-Legendre rule in z and 16 equidistant azimuths

    python code/import_ball_stroud.py --out DIR
"""
import argparse
import math
import sys
from pathlib import Path

import mpmath
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual
from rule_io import dumps_rule
from import_ball_literature import radial_rule

mpmath.mp.dps = 60
VOLUME = 4.0 * math.pi / 3.0
SOURCE = "A. H. Stroud, Approximate Calculation of Multiple Integrals, Prentice-Hall (1971), "


def signs(p):
    """All sign changes of the nonzero coordinates of p."""
    out = [[]]
    for c in p:
        out = [o + [s * c] for o in out for s in ((1, -1) if c != 0 else (1,))]
    return out


def sn5_4():
    n = 3
    X, W = [[0.0, 0.0, 0.0]], [4.0 / (n + 2) ** 2]
    s = 1 / mpmath.sqrt(n + 4)
    for i in range(n):
        ri = mpmath.sqrt(mpmath.mpf(i + 3) / (n + 4))
        base = [0] * i + [ri] + [s] * (n - i - 1)
        w = mpmath.mpf(2) ** (i + 1 - n) * (n + 4) / ((i + 2) * (i + 3) * (n + 2))
        for p in signs([float(c) for c in base]):
            pass
        for sg in signs([1] * (n - i)):
            X.append([float(c) for c in [0] * i + [sg[0] * ri] + [sg[k] * s for k in range(1, n - i)]])
            W.append(float(w))
    return X, W, "SN:5-4", 5


def sn5_6():
    n = 3
    sq = mpmath.sqrt(n + 4)
    u = mpmath.sqrt((1 - 2 / sq) / (n + 2))
    t = mpmath.sqrt(mpmath.mpf(2 * (n + 1)) / (n + 2)) / (n * sq)
    y = (1 + 2 / (n * sq)) / (n + 2)
    v, ub = mpmath.sqrt(y - t), mpmath.sqrt(y + (n - 1) * t)
    X, W = [], []
    w = 1.0 / ((n + 1) * 2 ** n)
    for sg in signs([1, 1, 1]):
        X.append([float(c * u) for c in sg])
        W.append(w)
    for i in range(n):
        for sg in signs([1, 1, 1]):
            q = [float(c * v) for c in sg]
            q[i] = float(sg[i] * ub)
            X.append(q)
            W.append(w)
    return X, W, "SN:5-6", 5


def gauss_legendre(m):
    xs, ws = [], []
    for x0 in np.polynomial.legendre.leggauss(m)[0]:
        x = mpmath.mpf(float(x0))
        for _ in range(8):
            x -= mpmath.legendre(m, x) / mpmath.diff(lambda z: mpmath.legendre(m, z), x)
        xs.append(x)
        dp = mpmath.diff(lambda z: mpmath.legendre(m, z), x)
        ws.append(2 / ((1 - x * x) * dp * dp))
    return xs, ws


def s3_7():
    # radial rule for the weight x^2 on [-1, 1]: nodes +-a, +-b with a^2, b^2 the roots of 63 y^2 - 70 y + 15
    y1, y2 = [(35 + s * mpmath.sqrt(280)) / 63 for s in (1, -1)]
    a, b = mpmath.sqrt(y1), mpmath.sqrt(y2)
    # weights from x^0 and x^2: 2 wa + 2 wb = 2/3, 2 wa a^2 + 2 wb b^2 = 2/5
    A = mpmath.matrix([[1, 1], [a * a, b * b]])
    wa, wb = mpmath.lu_solve(A, mpmath.matrix([mpmath.mpf(1) / 3, mpmath.mpf(1) / 5]))
    radial = [(-a, wa), (-b, wb), (b, wb), (a, wa)]
    zs, zw = gauss_legendre(4)
    X, W = [], []
    for r, wr in radial:
        for j in range(4):
            c = mpmath.cos(mpmath.pi * (2 * j + 1) / 8)
            for k in range(4):
                s = mpmath.sqrt(1 - zs[k] ** 2)
                X.append([float(r * mpmath.sqrt(1 - c * c) * s), float(r * c * s), float(r * zs[k])])
                W.append(float(mpmath.mpf(3) / 16 * wr * zw[k]))
    tot = math.fsum(W)
    return X, [w / tot for w in W], "S3 degree 7 (64 points)", 7


def s3_15():
    rho, om = radial_rule(4)
    zs, zw = gauss_legendre(8)
    X, W = [], []
    for r, wr in zip(rho, om):
        for j in range(8):
            cj = math.sqrt(1 - float(zs[j]) ** 2)
            for k in range(1, 17):
                X.append([r * cj * math.cos(k * math.pi / 8), r * cj * math.sin(k * math.pi / 8), r * float(zs[j])])
                W.append(float(wr * zw[j] * mpmath.mpf(3) / 32))
    tot = math.fsum(W)
    return X, [w / tot for w in W], "S3 degree 15 (512 points)", 15


def rules():
    for f in (sn5_4, sn5_6, s3_7, s3_15):
        X, W, number, degree = f()
        X = np.array(X)
        W = np.array(W) * VOLUME
        res = moment_residual("ball", degree, X, W)
        if not (res < 1e-11 and W.min() > 0 and margin("ball", X) > 0):
            raise ValueError("%s: residual %.2e" % (number, res))
        sym = rule_symmetry_key(dict(domain="ball", nodes=X, weights=W))
        yield dict(id="CA-B3-%02d-%d-PI-ST" % (degree, len(W)), family="stroud_1971", domain="ball", dimension=3,
                   degree=degree, points=len(W), quality="PI", origin="literature", symmetry=sym, author="Stroud",
                   source=SOURCE + "rule " + number,
                   method="Nodes and weights computed from the closed formulas of the rule %s (60 digits, rounded to double precision); imported by code/import_ball_stroud.py." % number,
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
