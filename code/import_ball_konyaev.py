"""Konyaev's seven rules of degree 9 for the unit ball B^3, invariant under the icosahedral group, from the closed formulas.

S. I. Konyaev, Ninth-order quadrature formulas invariant with respect to the icosahedral group, Dokl. Akad. Nauk SSSR 233(5)
(1977) 784-787, rules 1-7 for the weight 3/(4 pi) on the ball: the centre and spheres on which lie the 12 vertices (a), the 30 edge
midpoints (b) or the 20 face centres (c) of an icosahedron (poles and two rings at the polar angle arctan 2, azimuths 2 pi k / 5 in the
upper and pi (2k + 1) / 5 in the lower ring), rule 1 with 45, 2 with 53, 3 with 55, 4 with 73, 5 with 71, 6 with 81 and 7 with 63 nodes.
Rules 5 and 6 have negative weights, in rule 3 nodes lie outside the ball.  Formulas with 60 digits, rounded to double precision,
nothing is moved.  Misprints of the copy of the paper that we read are fixed by the moment equations and named in the source of
the rule.

    python code/import_ball_konyaev.py --out DIR
"""
import argparse
import itertools
import math
import sys
from pathlib import Path

from flint import arb, ctx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual, quality
from arb_helpers import atan, cos, sin, sqrt
from rule_io import dumps_rule

ctx.dps = 60
VOLUME = 4.0 * math.pi / 3.0


def ico_sets():
    """Vertices, edge midpoints and face centres of the icosahedron, 60 digits, in the orientation of the paper."""
    th = atan(2)
    V = [(arb(0), arb(0), arb(1)), (arb(0), arb(0), arb(-1))]
    for k in range(5):
        V.append((sin(th) * cos(2 * arb.pi() * k / 5), sin(th) * sin(2 * arb.pi() * k / 5), cos(th)))
        V.append((sin(th) * cos(arb.pi() * (2 * k + 1) / 5), sin(th) * sin(arb.pi() * (2 * k + 1) / 5), -cos(th)))
    dist = lambda i, j: sqrt(sum((a - b) * (a - b) for a, b in zip(V[i], V[j])))
    edge = min((dist(i, j) for i, j in itertools.combinations(range(12), 2)), key=float)
    adj = lambda i, j: abs(dist(i, j) - edge) < arb(10) ** -40
    unit = lambda c: [x / sqrt(sum(y * y for y in c)) for x in c]
    C = [unit([sum(V[i][k] for i in f) for k in range(3)]) for f in itertools.combinations(range(12), 3)
         if adj(f[0], f[1]) and adj(f[1], f[2]) and adj(f[0], f[2])]
    E = [unit([V[i][k] + V[j][k] for k in range(3)]) for i, j in itertools.combinations(range(12), 2) if adj(i, j)]
    return {"v": V, "e": E, "c": C}


def formulas():
    """The seven rules of the paper for the ball: centre weight, orbits (type, squared radius, weight).  v = 12 vertices, e = 30 edge
    midpoints, c = 20 face centres.  Rule number -> (centre weight, orbits, note)."""
    q, s = arb, sqrt
    r2 = q(9) / 11                                  # rho = 3 / sqrt 11
    R = {}
    s31 = s(31)
    R[1] = (q(2096) / 42525, [("v", (81 - 6 * s31) / 121, (491691 + 54101 * s31) / 21092400),
                              ("v", (81 + 6 * s31) / 121, (491691 - 54101 * s31) / 21092400),
                              ("c", r2, q(1331) / 68040)],
            "the printed weight 1331/102060 of the face centres is a misprint, the sum of the weights gives 1331/68040")
    def two(tag, num, den, root, d, w0, w1, wden, sign=1):
        return [(tag, (num + t * den * s(root)) / d, (w0 - sign * t * w1 * s(root)) / wden) for t in (-1, 1)]
    R[2] = (q(176816) / 3444525, [("v", r2, q(6655) / 367416)] + two("c", 6561, 54, 2071, 10153, 10433787053, 65307027, 570688902000), "")
    R[3] = (q(17984) / 382725, [("e", r2, q(10648) / 688905)] + two("v", 729, 18, 334, 1045, 187648882, 8048069, 9203770800), "")
    R[4] = (q(19799) / 382725, [("v", r2, q(6655) / 551124)] + two("e", 2916, 18, 3529, 4543, 3255160187, 9913756, 243114574500), "")
    R[5] = (q(190016) / 3444525, [("e", r2, q(10648) / 229635)] + two("c", 6561, 54, 1246, 10813, -1915215386, 184426701, 171675126000),
            "the numerator -191521386 of the weights in the copy of the paper that we read lacks a digit; the moment equations give -1915215386")
    R[6] = (q(323) / 6075, [("c", r2, -q(1331) / 34020)] + two("e", 324, 6, 331, 517, 8113803, 191108, 281515500, sign=-1), "")
    R[7] = (q("0.051930763990269487804"),
            [("v", q("0.9145334793316461806") ** 2, q("0.016237143025747863785")),
             ("e", q("0.6385405657106021713") ** 2, q("0.015899487433403549174")),
             ("c", q("0.9370473975384996185") ** 2, q("0.013811944834932483578"))],
            "the digit 3 in the ninth place of the weight of the vertices, printed 0.016237146025747863785 in the copy that we read, follows from the moment equations; the numbers are given to about 20 digits")
    return R


def build(number):
    sets = ico_sets()
    a0, orbs, note = formulas()[number]
    X, W = [[0.0, 0.0, 0.0]], [a0]
    for tag, r2, w in orbs:
        r = sqrt(r2)
        for p in sets[tag]:
            X.append([r * x for x in p])
            W.append(w)
    assert abs(sum(W) - 1) < arb(10) ** -17, sum(W)
    return np.array([[float(x) for x in p] for p in X]), np.array([float(w) for w in W]) * VOLUME, note


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for number in range(1, 8):
        X, W, note = build(number)
        res = moment_residual("ball", 9, X, W)
        if not res < 1e-11:
            raise ValueError("rule %d: residual %.2e" % (number, res))
        q = quality(W.min(), margin("ball", X))
        rule = dict(id="CA-B3-09-%d-%s-KO" % (len(W), q), family="konyaev_1977", domain="ball", dimension=3, degree=9, points=len(W),
                    quality=q, origin="literature", symmetry=rule_symmetry_key(dict(domain="ball", nodes=X, weights=W)), author="Konyaev",
                    source="S. I. Konyaev, Dokl. Akad. Nauk SSSR 233(5) (1977) 784-787, rule %d for the ball%s" % (number, " (%s)" % note if note else ""),
                    method="Nodes and weights computed from the closed formulas of the paper (60 digits, rounded to double precision); imported by code/import_ball_konyaev.py.",
                    nodes=X.tolist(), weights=W.tolist())
        path = a.out / (rule["id"] + ".json")
        path.write_text(dumps_rule(rule), encoding="utf8")
        print(path, rule["symmetry"], len(W), "residual %.1e" % res)


if __name__ == "__main__":
    main()
