"""Import the 4D rules of Frontin et al. (Appl. Numer. Math. 166 (2021) 92-113, arXiv:2012.08701) on the tesseract and the pentatope.

Usage: python code/import_frontin_2021.py DIR --out OUT_DIR

DIR holds the electronic supplementary files of the article (CC BY 4.0, 32 significant digits), the expanded node lists
mmc2.txt (pentatope, degrees 2-16) and mmc4.txt (tesseract, degrees 3-17).  Each block starts with "# Rule degree: n (N pts)"
and has one node per line (x1 x2 x3 x4 w).  The tesseract of the files is [-1, 1]^4 (weights sum to 16), as in the atlas, nothing is
mapped.  The pentatope of the files is {x_i >= -1, x_1 + .. + x_4 <= -2} (weights sum to 2/3); the atlas map x -> (x + 1) / 2,
w -> w / 16 gives the atlas pentatope {x_i >= 0, sum <= 1} (volume 1/24).  The numbers are computed in exact decimal arithmetic
and rounded once to binary64.
"""
import argparse
import json
import re
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual
from rule_io import dumps_rule

SOURCE = ("C. V. Frontin, G. S. Walters, F. D. Witherden, C. W. Lee, D. M. Williams, D. L. Darmofal, Foundations of space-time finite "
          "element methods: Polytopes, interpolation, and integration, Applied Numerical Mathematics 166 (2021) 92-113, "
          "https://doi.org/10.1016/j.apnum.2021.03.019, arXiv:2012.08701")
FILES = {"tesseract": "mmc4.txt", "pentatope": "mmc2.txt"}
PREFIX = {"tesseract": "C4", "pentatope": "T4"}


def blocks(path):
    """(degree, count, rows) of every block of an expanded file; rows are lists of five Decimals."""
    out = []
    for line in path.read_text(encoding="utf8").splitlines():
        m = re.match(r"#\s*Rule degree:\s*(\d+)\s*\((\d+)\s*pts\)", line)
        if m:
            out.append((int(m.group(1)), int(m.group(2)), []))
        elif line.strip() and not line.startswith("#"):
            out[-1][2].append([Decimal(v) for v in line.split()])
    return out


def rules(directory, domain):
    for degree, count, rows in blocks(directory / FILES[domain]):
        if len(rows) != count:
            raise ValueError("%s degree %d: %d rows instead of %d" % (domain, degree, len(rows), count))
        with localcontext() as ctx:
            ctx.prec = 100
            if domain == "pentatope":
                data = [[float((x + 1) / 2) for x in r[:4]] + [float(r[4] / 16)] for r in rows]
            else:
                data = [[float(x) for x in r] for r in rows]
        A = np.array(data)
        X, W = A[:, :4], A[:, 4]
        error = moment_residual(domain, degree, X, W)
        if not (W.min() > 0 and margin(domain, X) >= -1e-12 and error < 1e-11):
            raise ValueError("%s degree %d: expected a PI rule (residual %.2e, min weight %.2e, margin %.2e)"
                             % (domain, degree, error, W.min(), margin(domain, X)))
        if margin(domain, X) < 0:
            raise ValueError("%s degree %d: node outside" % (domain, degree))
        sym = rule_symmetry_key(dict(domain=domain, nodes=X, weights=W))
        yield dict(id="CA-%s-%02d-%d-PI-FR" % (PREFIX[domain], degree, count), family="frontin_2021", domain=domain, dimension=4,
                   degree=degree, points=count, quality="PI", origin="literature", symmetry=sym, author="Frontin et al.",
                   source=SOURCE + ", supplementary file " + FILES[domain]
                   + ("; mapped affinely to the atlas pentatope: x -> (x + 1) / 2, w -> w / 16" if domain == "pentatope" else ""),
                   method=("Published expanded nodes and weights (32 digits), rounded once to binary64"
                           + (" after the map x -> (x + 1) / 2, w -> w / 16 to the atlas pentatope" if domain == "pentatope" else "")
                           + ". Imported by code/import_frontin_2021.py."),
                   nodes=[list(map(float, row)) for row in A[:, :4]], weights=[float(w) for w in W])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for domain in FILES:
        out = a.out / domain
        out.mkdir(parents=True, exist_ok=True)
        for r in rules(a.directory, domain):
            (out / (r["id"] + ".json")).write_text(dumps_rule(r), encoding="utf8")
            print(r["id"], r["symmetry"])


if __name__ == "__main__":
    main()
