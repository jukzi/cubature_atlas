"""Product rule on the 4-ball: Gauss-Jacobi radial shells times a fully symmetric S3 rule.

python code/hyperball_product.py --degree 15 --shells 8 --out results

Every shell is a scaled copy of the atlas hypersphere rule CA-S3-<degree>-*-PI-MSYM, so the
result is invariant under the full group B4.  It is a fill-in rule (about 8-10 times the
expected node count); node reduction starts from it.
"""
import argparse
import glob
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import roots_jacobi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from rule_io import load_rule, write_rule


def product(degree, shells):
    path = sorted(glob.glob(str(ROOT / f"rules/atlas/sym/PI/hypersphere/CA-S3-{degree:02d}-*-PI-MSYM.json")))[0]
    sphere = load_rule(path)
    x = np.array(sphere["nodes"])
    w = np.array(sphere["weights"])
    w = w / w.sum()
    t, wj = roots_jacobi(shells, 0, 3)
    r = (t + 1) / 2
    wr = wj / 16
    vol = math.pi ** 2 / 2
    nodes = np.concatenate([ri * x for ri in r])
    weights = np.concatenate([vol * 4 * wri * w for wri in wr])
    return nodes, weights, Path(path).name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--shells", type=int, default=0, help="default (degree+1)/2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    shells = args.shells or (args.degree + 1) // 2
    nodes, weights, source = product(args.degree, shells)
    key = f"CA-B4-{args.degree:02d}-{len(nodes)}-PI-MSYM"
    command = f"python code/hyperball_product.py --degree {args.degree} --shells {shells} --out results"
    rule = dict(id=key, domain="hyperball", family="minimal_fully_symmetric", dimension=4,
                degree=args.degree, points=len(nodes), quality="PI", origin="found",
                status="proposed", symmetry="full", nodes=nodes.tolist(), weights=weights.tolist(),
                method=f"Product of {shells} Gauss-Jacobi radial shells (weight r^3) and the atlas rule {source}; fill-in rule far above the expected node count.",
                reproduce=dict(script="code/hyperball_product.py", command=command, seed=None))
    args.out.mkdir(exist_ok=True, parents=True)
    write_rule(args.out / (key + ".json"), rule)
    print(key)


if __name__ == "__main__":
    main()
