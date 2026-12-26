"""Import the prism rules of Diallo and Worku (arXiv:2601.14488) from the authors' expanded BigFloat CSVs.

Usage: python code/import_prism_dw.py DATA/published-results/pri/expanded_hp --out OUT_DIR

The prism of the files is the triangle (-1,-1), (1,-1), (-1,1) times z in [-1,1] (weights sum to 4).  The atlas map
x -> (x+1)/2, y -> (y+1)/2 and w -> w/4 gives the atlas prism (volume 1); nodes are rounded once to binary64.
The authors' repository is MIT licensed.
"""
import argparse
import csv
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

SOURCE = ("https://github.com/mdiallo-fula/SymmetricPositiveInteriorCubatures.jl/blob/"
          "354d5f2152d7bdd2680c16bd127d7091796c1a97/data/published-results/pri/expanded_hp/")


def convert(path):
    degree, count = map(int, re.search(r"=\((\d+),(\d+)\)", path.name).groups())
    nodes = []
    with path.open(encoding="utf8") as file, localcontext() as ctx:
        ctx.prec = 100
        reader = csv.reader(file)
        if next(reader) != ["x-coordinate", "y_coordinate", "z-coordinate", "weight"]:
            raise ValueError(f"{path.name}: unexpected header")
        for row in reader:
            x, y, z, w = map(Decimal, row)
            nodes.append([float((x+1)/2), float((y+1)/2), float(z), float(w/4)])
    if len(nodes) != count:
        raise ValueError(f"{path.name}: unexpected node count")
    A = np.array(nodes)
    X, W = A[:, :3], A[:, 3]
    sym = rule_symmetry_key(dict(domain="prism", nodes=X, weights=W))
    error = moment_residual("prism", degree, X, W)
    if not (W.min() > 0 and margin("prism", X) >= 0 and error < 1e-12):
        raise ValueError(f"{path.name}: expected a PI rule, residual {error}")
    return dict(id=f"CA-W3-{degree:02d}-{count}-PI-DW", family="diallo_worku_2026", domain="prism", dimension=3,
                degree=degree, points=count, quality="PI", origin="literature", symmetry=sym, author="Diallo–Worku",
                source=f"M. Diallo and Z. A. Worku, arXiv:2601.14488. {SOURCE}{path.name.replace(' ', '%20')}",
                method="Published expanded nodes mapped to the atlas prism (x,y -> (x+1)/2, weights / 4) before rounding "
                       "to binary64. Imported by code/import_prism_dw.py.",
                nodes=nodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.directory.glob("*.csv")):
        rule = convert(path)
        out = args.out / (rule["id"] + ".json")
        with out.open("x", encoding="utf8") as file:
            header = json.dumps(rule, ensure_ascii=False, indent=1).split(' "nodes":')[0]
            file.write(header + ' "nodes": [\n')
            file.write(",\n".join("  " + json.dumps(row) for row in rule["nodes"]))
            file.write("\n ]\n}\n")
        print(rule["id"], rule["symmetry"])
