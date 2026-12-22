"""Import Diallo–Worku Table 6 from the authors' expanded pyramid CSVs.

https://arxiv.org/abs/2601.14488, Table 6, column New.
Pass the data/published-results/pyr/expanded_hp directory as the first argument.
"""

import argparse
import csv
from decimal import Decimal, localcontext
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual


SOURCE = ("https://github.com/mdiallo-fula/SymmetricPositiveInteriorCubatures.jl/blob/"
          "354d5f2152d7bdd2680c16bd127d7091796c1a97/data/published-results/pyr/expanded_hp/")
# The directory also includes 33- and 59-node alternatives for degrees 7 and 9.
COUNTS = [1, 5, 6, 10, 15, 23, 31, 44, 56, 76, 92, 120, 142, 175, 203,
          254, 293, 344, 394, 464, 522, 595, 665, 756, 843, 942, 1050, 1171, 1275, 1417]


def convert(directory, degree):
    count = COUNTS[degree-1]
    name = f"(degree,nodes)=({degree},{count}).csv"
    nodes = []
    with (directory / name).open(encoding="utf8") as file, localcontext() as ctx:
        ctx.prec = 100
        reader = csv.reader(file)
        if next(reader) != ["x-coordinate", "y_coordinate", "z-coordinate", "weight"]:
            raise ValueError(f"{name}: unexpected header")
        for row in reader:
            x, y, z, w = map(Decimal, row)
            nodes.append([float(x), float(y), float((1+z)/2), float(w/2)])
    if len(nodes) != count:
        raise ValueError(f"{name}: unexpected node count")
    X, W = np.array(nodes)[:, :3], np.array(nodes)[:, 3]
    sym = rule_symmetry_key(dict(domain="pyramid", nodes=X, weights=W))
    error = moment_residual("pyramid", degree, X, W)
    if not (sym == "full" and W.min() > 0 and margin("pyramid", X) > 0 and error < 1e-12):
        raise ValueError(f"{name}: expected a fully symmetric PI rule, residual {error}")
    return dict(id=f"CA-P3-{degree:02d}-{count}-PI-DW", family="diallo_worku_2026",
                domain="pyramid", dimension=3, degree=degree, points=count,
                quality="PI", origin="literature", symmetry=sym, author="Diallo–Worku",
                source=f"M. Diallo and Z. A. Worku, arXiv:2601.14488, Table 6. {SOURCE}{name}",
                method="Published expanded nodes with z mapped to (1+z)/2 and weights halved "
                       "before rounding to binary64. Imported by code/import_pyramid_dw.py.",
                nodes=nodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", choices=range(1, 31), default=range(1, 11))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for degree in args.degrees:
        rule = convert(args.directory, degree)
        path = args.out / (rule["id"] + ".json")
        with path.open("x", encoding="utf8") as file:
            header = json.dumps(rule, ensure_ascii=False, indent=1).split(' "nodes":')[0]
            file.write(header + ' "nodes": [\n')
            file.write(",\n".join("  " + json.dumps(row) for row in rule["nodes"]))
            file.write("\n ]\n}\n")
        print(path)
