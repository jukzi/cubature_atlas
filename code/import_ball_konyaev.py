"""Konyaev's 45-point rule of degree 9 for the unit ball B^3, invariant under the icosahedral group, from its closed formulas.

S. I. Konyaev, Ninth-order quadrature formulas invariant with respect to the icosahedral group, Dokl. Akad. Nauk SSSR 233(5)
(1977) 784-787 (rule 1 for the weight 3/(4 pi) on the ball):
    centre, weight a0 = 2096/42525;  12 icosahedron vertices on the spheres rho_1,2 = sqrt(81 -/+ 6 sqrt 31) / 11 with the
    weights a_1,2 = (491691 +/- 54101 sqrt 31) / 21092400;  20 face centres on the sphere rho_c = 3 / sqrt 11.
The weight of the face centres follows from the sum of the weights (equal to 1, equal to 1331/68040); the paper prints 1331/102060, a misprint.  Vertices: the poles
and two rings at the polar angle arctan 2, azimuths 2 pi k / 5 (upper ring) and pi (2k + 1) / 5 (lower ring).  60 digits,
rounded to double precision, nothing is moved.

    python code/import_ball_konyaev.py --out DIR
"""
import argparse
import itertools
import math
import sys
from pathlib import Path

from flint import arb, arb_mat, ctx
from arb_helpers import sqrt, sin, cos, atan
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual
from rule_io import dumps_rule

ctx.dps = 60
VOLUME = 4.0 * math.pi / 3.0


def build():
    th = atan(2)
    V = [(arb(0), arb(0), arb(1)), (arb(0), arb(0), arb(-1))]
    for k in range(5):
        V.append((sin(th) * cos(2 * arb.pi() * k / 5), sin(th) * sin(2 * arb.pi() * k / 5), cos(th)))
        V.append((sin(th) * cos(arb.pi() * (2 * k + 1) / 5), sin(th) * sin(arb.pi() * (2 * k + 1) / 5), -cos(th)))
    def distance(p, q):
        delta=[a-b for a,b in zip(p,q)]
        return sqrt(sum(v*v for v in delta))
    edge = min((distance(p,q) for p,q in itertools.combinations(V,2)),key=float)
    adj = lambda i,j: abs(distance(V[i],V[j])-edge)<arb(10)**-40
    C = []
    for f in itertools.combinations(range(12), 3):
        if adj(f[0], f[1]) and adj(f[1], f[2]) and adj(f[0], f[2]):
            c = [sum(V[i][k] for i in f) for k in range(3)]
            n = sqrt(sum(x * x for x in c))
            C.append([x / n for x in c])
    s31 = sqrt(31)
    rho = [sqrt(81 - 6 * s31) / 11, sqrt(81 + 6 * s31) / 11]
    a = [(491691 + 54101 * s31) / 21092400, (491691 - 54101 * s31) / 21092400]
    a0 = arb(2096) / 42525
    c = (1 - a0 - 12 * (a[0] + a[1])) / 20
    assert abs(c - arb(1331) / 68040) < arb(10) ** -50
    X, W = [[0.0, 0.0, 0.0]], [a0]
    for r, w in zip(rho, a):
        for p in V:
            X.append([r * x for x in p])
            W.append(w)
    rc = 3 / sqrt(11)
    for p in C:
        X.append([rc * x for x in p])
        W.append(c)
    return np.array([[float(x) for x in p] for p in X]), np.array([float(w) for w in W]) * VOLUME


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    X, W = build()
    res = moment_residual("ball", 9, X, W)
    if not (res < 1e-11 and W.min() > 0 and margin("ball", X) > 0):
        raise ValueError("residual %.2e" % res)
    rule = dict(id="CA-B3-09-45-PI-KO", family="konyaev_1977", domain="ball", dimension=3, degree=9, points=len(W), quality="PI",
                origin="literature", symmetry=rule_symmetry_key(dict(domain="ball", nodes=X, weights=W)), author="Konyaev",
                source="S. I. Konyaev, Dokl. Akad. Nauk SSSR 233(5) (1977) 784-787, rule 1 for the ball (the printed weight 1331/102060 of the face centres is a misprint, the sum of the weights gives 1331/68040)",
                method="Nodes and weights computed from the closed formulas of the paper (60 digits, rounded to double precision); imported by code/import_ball_konyaev.py.",
                nodes=X.tolist(), weights=W.tolist())
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / (rule["id"] + ".json")
    path.write_text(dumps_rule(rule), encoding="utf8")
    print(path, rule["symmetry"], len(W), "residual %.1e" % res)


if __name__ == "__main__":
    main()
