"""Import the pentatope rules of Williams, Frontin, Miller, Darmofal (Comput. Math. Appl. 80 (2020) 1405-1420), Section 4.

Usage: python code/import_williams_2020.py --out OUT_DIR

The rules S0..S5 (1, 5, 15, 35, 70, 126 points; degrees 1, 2, 3, 5, 6, 8) are given in the paper by orbit parameters of the
regular pentatope in barycentric coordinates lambda = permute[(...)] and per-node weights w_k with sum w = 1 (fraction of the volume).
The atlas pentatope {x_i >= 0, sum x_i <= 1} has volume 1/24: weights w_k / 24, node (lambda_1, ..., lambda_4) of the permuted
barycentric vector.  The first four rules are printed with 32 digits, S4 and S5 with 15 digits; the numbers are used as printed
(exact decimal arithmetic, rounded once to binary64).
"""
import argparse
import itertools
import sys
from decimal import Decimal as D, localcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual
from rule_io import dumps_rule

SOURCE = ("D. M. Williams, C. V. Frontin, E. A. Miller, D. L. Darmofal, A family of symmetric, optimized quadrature rules for "
          "pentatopes, Computers and Mathematics with Applications 80 (2020) 1405-1420, https://doi.org/10.1016/j.camwa.2020.07.004, Section 4")

# orbit shapes: function of the parameters a -> the five barycentric values (before permuting)
A4 = lambda a: [a[0]] * 4 + [1 - 4 * a[0]]
A32 = lambda a: [a[0]] * 3 + [(1 - 3 * a[0]) / 2] * 2
A311 = lambda a: [a[0]] * 3 + [a[1], 1 - 3 * a[0] - a[1]]
A221 = lambda a: [a[0]] * 2 + [a[1]] * 2 + [1 - 2 * a[0] - 2 * a[1]]
A5 = lambda a: [a[0]] * 5

# degree: (orbits as (shape, parameter indices), alphas, weights)
RULES = {
    1: ([(A5, [0])], ["1/5"], ["1"]),
    2: ([(A4, [0])], ["0.11835034190722738822731940899757"], ["1/5"]),
    3: ([(A4, [0]), (A32, [1])],
        ["0.05666638104005152637432374262971", "0.08282378463560803594223358459203"],
        ["0.01971744594977651449108080328187", "0.09014127702511173789723386562400"]),
    5: ([(A4, [0]), (A32, [1]), (A311, [2, 3])],
        ["0.08639272923225102540634168235556", "0.02401496720062019571417799568280", "0.29381800402893687440553094347706",
         "0.06247517556258090631882140542075"],
        ["0.05144687284129603743743075483508", "0.01075810672318828174753857496171", "0.03175922842808185514451579933848"]),
    6: ([(A4, [0]), (A4, [1]), (A32, [2]), (A311, [3, 4]), (A221, [5, 6])],
        ["0.154743213149364", "0.243583446244066", "0.045742589279674", "0.034061388191316", "0.153237752298796",
         "0.042203997139861", "0.211681755872075"],
        ["0.027287104452858", "0.030022493650412", "0.010857537843152", "0.004213752156913", "0.017353386263795"]),
    8: ([(A5, [0]), (A4, [1]), (A311, [2, 3]), (A311, [4, 5]), (A311, [6, 7]), (A221, [8, 9]), (A221, [10, 11])],
        ["1/5", "0.041850193209872", "0.013234490721597", "0.279965061732618", "0.183538643543872", "0.051063845643639",
         "0.311385773831175", "0.014631015332223", "0.032042227982220", "0.160928155464441", "0.088725307776945",
         "0.403464343042675"],
        ["0.018477072894310", "0.003356028785577", "0.001166950584118", "0.019804745119265", "0.005373375682319",
         "0.007544402046650", "0.007050309802142"]),
}


def dec(s):
    if "/" in s:
        a, b = s.split("/")
        return D(a) / D(b)
    return D(s)


def rule(degree):
    orbits, alphas, weights = RULES[degree]
    nodes, ws = [], []
    with localcontext() as ctx:
        ctx.prec = 100
        al = [dec(a) for a in alphas]
        for (shape, idx), w in zip(orbits, weights):
            lam = shape([al[i] for i in idx])
            seen = set()
            for perm in itertools.permutations(lam):
                if perm in seen:
                    continue
                seen.add(perm)
                nodes.append([float(v) for v in perm[:4]])
                ws.append(float(dec(w) / 24))
    return np.array(nodes), np.array(ws)


def rules():
    for degree in RULES:
        X, W = rule(degree)
        error = moment_residual("pentatope", degree, X, W)
        tol = 1e-11
        if not (W.min() > 0 and margin("pentatope", X) >= -1e-12 and error < tol):
            raise ValueError("degree %d: expected a PI rule (residual %.2e, min weight %.2e, margin %.2e)"
                             % (degree, error, W.min(), margin("pentatope", X)))
        sym = rule_symmetry_key(dict(domain="pentatope", nodes=X, weights=W))
        digits = "32" if degree <= 5 else "15"
        yield dict(id="CA-T4-%02d-%d-PI-WI" % (degree, len(W)), family="williams_2020", domain="pentatope", dimension=4,
                   degree=degree, points=len(W), quality="PI", origin="literature", symmetry=sym, author="Williams et al.",
                   source=SOURCE,
                   method=("Published orbit parameters (%s digits), expanded to all permutations, per-node weights w/24 for the atlas "
                           "pentatope (volume 1/24), rounded once to binary64. Imported by code/import_williams_2020.py." % digits),
                   nodes=[list(map(float, row)) for row in X], weights=[float(w) for w in W])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = a.out / "pentatope"
    out.mkdir(parents=True, exist_ok=True)
    for r in rules():
        (out / (r["id"] + ".json")).write_text(dumps_rule(r), encoding="utf8")
        print(r["id"], r["symmetry"])


if __name__ == "__main__":
    main()
