"""Import the 4D rule of C. Shukla (Zenodo dataset, doi:10.5281/zenodo.24085371, CC BY 4.0): tesseract [-1, 1]^4, degree 7, 52 nodes.

Usage: python code/import_shukla_2026.py FILE --out OUT_DIR

FILE is rules/cube4_degree7_52nodes.txt of the dataset (columns x1 x2 x3 x4 w, weights sum to 1, so they are multiplied by 16 for the atlas).
The numbers are taken over unchanged (decimal approximations of the rule that the author certified); the moment equations are re-checked here.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual
from rule_io import dumps_rule

SOURCE = ("C. Shukla: Two cubature rules for the hypercube, with independent verification. Zenodo dataset (2026), "
          "doi:10.5281/zenodo.24085371, CC BY 4.0, file rules/cube4_degree7_52nodes.txt; weights multiplied by 16 (atlas tesseract volume)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    A = np.loadtxt(a.file)
    X = A[:, :4]
    W = A[:, 4] * 16.0
    error = moment_residual("tesseract", 7, X, W)
    if not (W.min() > 0 and margin("tesseract", X) > 0 and error < 1e-11):
        raise SystemExit("not a PI rule: residual %.2e, min weight %.2e, margin %.2e" % (error, W.min(), margin("tesseract", X)))
    count = len(W)
    sym = rule_symmetry_key(dict(domain="tesseract", nodes=X, weights=W))
    rule = dict(id="CA-C4-07-%d-PI-SH" % count, family="shukla_2026", domain="tesseract", dimension=4, degree=7, points=count,
                quality="PI", origin="literature", symmetry=sym, author="Shukla", source=SOURCE,
                method="Published nodes and weights, weights multiplied by 16. Imported by code/import_shukla_2026.py.",
                nodes=[[float(v) for v in row] for row in X], weights=[float(w) for w in W])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / (rule["id"] + ".json")).write_text(dumps_rule(rule), encoding="utf8")
    print(rule["id"], sym, "residual %.2e" % error)


if __name__ == "__main__":
    main()
