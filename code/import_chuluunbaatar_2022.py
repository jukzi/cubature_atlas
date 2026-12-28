"""Import the fully symmetric rules of Chuluunbaatar et al. (Comput. Math. Appl. 124 (2022) 89-97) on the pentatope (4-simplex).

Usage: python code/import_chuluunbaatar_2022.py DIR --out OUT_DIR

DIR holds the 4D files "dd4oPP_NNN.dat" of the supplementary material (PP = degree, NNN = number of nodes; 50 digits).  File format:
the second line is "dimension, degree, number of nodes", the fourth line gives the number of orbits of every type in the order
S5, S41, S32, S311, S221, S2111, S11111 (Table 1 of the paper); then, orbit by orbit, the weight followed by the distinct
barycentric coordinates lambda_i (in the order of the multiplicities m_i), the last one being fixed by sum m_i lambda_i = 1.
The rule of the paper is  int V dx = 1/d! sum_j w_j V(...)  over the nodes, so the weights of the atlas pentatope
{x_i >= 0, sum x_i <= 1} (volume 1/24) are w_j / 24; the node is (y_1, ..., y_4) of the barycentric coordinates (y_1, ..., y_5).
The numbers are computed in exact decimal arithmetic and rounded once to binary64.
"""
import argparse
import itertools
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual
from rule_io import dumps_rule

SOURCE = ("G. Chuluunbaatar, O. Chuluunbaatar, A. A. Gusev, S. I. Vinitsky, PI-type fully symmetric quadrature rules on the 3-, ..., "
          "6-simplexes, Computers and Mathematics with Applications 124 (2022) 89-97, https://doi.org/10.1016/j.camwa.2022.08.016")
# orbit types of the 4-simplex (d = 4), multiplicities m_1 >= ... >= m_r
TYPES = [(5,), (4, 1), (3, 2), (3, 1, 1), (2, 2, 1), (2, 1, 1, 1), (1, 1, 1, 1, 1)]


def parse(path):
    """(degree, nodes, weights) with Decimal weights/coordinates: nodes are the first four barycentric coordinates."""
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    dim, degree, count = (int(v) for v in lines[1].split())
    orbits = [int(v) for v in lines[3].split()]
    if dim != 4 or len(orbits) != len(TYPES):
        raise ValueError("%s is not a 4D file" % path)
    values = iter(Decimal(l if not l.startswith(".") else "0" + l) for l in lines[4:])
    nodes, weights = [], []
    with localcontext() as ctx:
        ctx.prec = 100
        for mult, n_orbits in zip(TYPES, orbits):
            for _ in range(n_orbits):
                w = next(values)
                free = [next(values) for _ in range(len(mult) - 1)]
                last = (1 - sum(m * v for m, v in zip(mult, free))) / mult[-1]
                lam = free + [last]
                base = [v for m, v in zip(mult, lam) for _ in range(m)]
                # all different permutations of the five coordinates, in lexicographic order of the index pattern
                seen = set()
                for perm in itertools.permutations(base):
                    if perm in seen:
                        continue
                    seen.add(perm)
                    nodes.append(list(perm[:4]))
                    weights.append(w / 24)
    if len(nodes) != count:
        raise ValueError("%s: %d nodes instead of %d" % (path, len(nodes), count))
    return degree, nodes, weights


def rules(directory):
    for path in sorted(directory.glob("dd4o*.dat")):
        degree, nodes, weights = parse(path)
        X = np.array([[float(v) for v in n] for n in nodes])
        W = np.array([float(w) for w in weights])
        error = moment_residual("pentatope", degree, X, W)
        if not (W.min() > 0 and margin("pentatope", X) >= -1e-12 and error < 1e-11):
            raise ValueError("degree %d: expected a PI rule (residual %.2e, min weight %.2e, margin %.2e)"
                             % (degree, error, W.min(), margin("pentatope", X)))
        sym = rule_symmetry_key(dict(domain="pentatope", nodes=X, weights=W))
        yield dict(id="CA-T4-%02d-%d-PI-CH" % (degree, len(W)), family="chuluunbaatar_2022", domain="pentatope", dimension=4,
                   degree=degree, points=len(W), quality="PI", origin="literature", symmetry=sym, author="Chuluunbaatar et al.",
                   source=SOURCE + ", supplementary file " + path.name,
                   method=("Published compact orbit data (50 digits), expanded to all permutations, weights w/24 for the atlas pentatope "
                           "(volume 1/24), rounded once to binary64. Imported by code/import_chuluunbaatar_2022.py."),
                   nodes=[list(map(float, row)) for row in X], weights=[float(w) for w in W])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = a.out / "pentatope"
    out.mkdir(parents=True, exist_ok=True)
    for r in rules(a.directory):
        (out / (r["id"] + ".json")).write_text(dumps_rule(r), encoding="utf8")
        print(r["id"], r["symmetry"])


if __name__ == "__main__":
    main()
