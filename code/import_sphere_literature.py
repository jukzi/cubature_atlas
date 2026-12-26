"""Import cubature rules on the unit sphere S^2 from the literature (nodes on the sphere, weights summing to 4 pi).

Lebedev rules (octahedral symmetry with inversion, positive weights) come from SciPy's `scipy.integrate.lebedev_rule`
(orders 3 to 131).  Womersley's efficient spherical t-designs (equal weights 4 pi / N) are read from the point files
of https://web.maths.unsw.edu.au/~rsw/Sphere/EffSphDes/ : `sf<degree>.<N>` (spherical designs) and `ss<degree>.<N>`
(symmetric, i.e. antipodal designs); every row holds the three Cartesian coordinates of one node.

    python code/import_sphere_literature.py lebedev --out DIR [--max-degree 131]
    python code/import_sphere_literature.py womersley --sf DIR_SF --ss DIR_SS --out DIR [--max-degree 100]
"""
import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual
from rule_io import dumps_rule

AREA = 4.0 * math.pi
WOMERSLEY_URL = "https://web.maths.unsw.edu.au/~rsw/Sphere/EffSphDes/"


def build_rule(family, tag, degree, X, W, author, source, method):
    count = len(W)
    res = moment_residual("sphere", degree, X, W)
    marg = margin("sphere", X)
    if not (res < 1e-11 and W.min() > 0 and marg > -1e-12):
        raise ValueError("%s degree %d: residual %.2e, min weight %.2e, margin %.2e" % (family, degree, res, W.min(), marg))
    sym = rule_symmetry_key(dict(domain="sphere", nodes=X, weights=W))
    return dict(id="CA-S2-%02d-%d-PI-%s" % (degree, count, tag), family=family, domain="sphere", dimension=3,
                degree=degree, points=count, quality="PI", origin="literature", symmetry=sym,
                author=author, source=source, method=method, nodes=X.tolist(), weights=W.tolist())


def lebedev_rules(max_degree):
    from scipy.integrate import lebedev_rule
    import scipy
    for order in range(1, max_degree + 1):
        try:
            X, W = lebedev_rule(order)
        except Exception:
            continue
        X = np.asarray(X, dtype=float).T
        W = np.asarray(W, dtype=float)
        if W.min() <= 0:
            print("order %d has a negative weight, skipped (the family holds PI rules)" % order, file=sys.stderr)
            continue
        yield build_rule(
            "lebedev_laikov_1999", "LEB", order, X, W, "Lebedev, Laikov",
            "V. I. Lebedev and D. N. Laikov, A quadrature formula for the sphere of the 131st algebraic order of accuracy, Doklady Mathematics 59(3) (1999) 477-481",
            "Nodes and weights from scipy.integrate.lebedev_rule (SciPy %s) as returned, unchanged; imported by code/import_sphere_literature.py." % scipy.__version__)


def read_points(path):
    X = np.loadtxt(path, dtype=float)
    return X.reshape(-1, 3)


def womersley_rules(sf_dir, ss_dir, max_degree):
    for kind, directory, tag, label in (("sf", sf_dir, "WOM", "spherical t-design"), ("ss", ss_dir, "WOM", "symmetric (antipodal) spherical t-design")):
        if directory is None:
            continue
        for path in sorted(Path(directory).iterdir()):
            m = re.fullmatch(kind + r"(\d+)\.(\d+)", path.name)
            if not m or int(m.group(1)) > max_degree:
                continue
            degree, count = int(m.group(1)), int(m.group(2))
            X = read_points(path)
            if len(X) != count:
                raise ValueError("%s: %d rows, expected %d" % (path.name, len(X), count))
            W = np.full(count, AREA / count)
            yield build_rule(
                "womersley_2018", tag, degree, X, W, "Womersley",
                "R. S. Womersley, Efficient spherical designs with good geometric properties, in: Contemporary Computational Mathematics, Springer (2018) 1243-1285; point file %s%s" % (
                    WOMERSLEY_URL, path.name),
                "Published %s with %d points, equal weights 4 pi / N, coordinates as in the point file; imported by code/import_sphere_literature.py." % (label, count))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["lebedev", "womersley"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sf", type=Path)
    ap.add_argument("--ss", type=Path)
    ap.add_argument("--max-degree", type=int, default=131)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rules = lebedev_rules(a.max_degree) if a.which == "lebedev" else womersley_rules(a.sf, a.ss, a.max_degree)
    for r in rules:
        path = a.out / (r["id"] + ".json")
        path.write_text(dumps_rule(r), encoding="utf8")
        print(path, r["symmetry"], len(r["nodes"]))


if __name__ == "__main__":
    main()
