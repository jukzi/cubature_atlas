"""Boundary-collocated fill-in rule of the 4-ball: Gauss-Radau shells in t = r^2 times a symmetric S3 rule.

python code/hyperball_radau_product.py --degree 19 --out results

The shell t = 1 carries the atlas S3 rule itself, so the boundary nodes form a positive rule of degree n on the
3-sphere.  Reduce it with `hyperball_orbit_reduce.py --protect`.
"""
import argparse
import glob
import math
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import legendre
from scipy.special import roots_jacobi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from rule_io import load_rule, write_rule


def radau(m):
    """Gauss-Radau nodes in t on [0, 1] with weight t, fixed node t = 1 (exact to degree 2m - 2)."""
    x, _ = roots_jacobi(m - 1, 1, 1)
    nodes = np.r_[(x + 1) / 2, 1.0]
    big, wb = roots_jacobi(m + 2, 0, 1)
    tb, wtb = (big + 1) / 2, wb / 4
    basis = np.vander(nodes, m, increasing=True).T
    moments = np.array([(wtb * tb ** k).sum() for k in range(m)])
    return nodes, np.linalg.solve(basis, moments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    n = args.degree
    m = 1
    while 2 * m - 2 < n // 2:
        m += 1
    t, wt = radau(m)
    wt = wt / wt.sum()
    path = sorted(glob.glob(str(ROOT / f"rules/atlas/sym/PI/hypersphere/CA-S3-{n:02d}-*-PI-MSYM.json")))[0]
    sphere = load_rule(path)
    x = np.array(sphere["nodes"])
    w = np.array(sphere["weights"])
    w = w / w.sum()
    vol = math.pi ** 2 / 2
    nodes = np.concatenate([math.sqrt(a) * x for a in t])
    weights = np.concatenate([vol * b * w for b in wt])
    key = f"CA-B4-{n:02d}-{len(nodes)}-PI-SBP"
    rule = dict(id=key, domain="hyperball", family="boundary_collocated", dimension=4, degree=n, points=len(nodes),
                quality="PI", origin="found", status="proposed", symmetry="full", nodes=nodes.tolist(),
                weights=weights.tolist(),
                method=f"Product of {m} Gauss-Radau shells in t=r^2 (weight t, shell t=1) and the atlas rule {Path(path).name}; fill-in rule.",
                reproduce=dict(script="code/hyperball_radau_product.py",
                               command=f"python code/hyperball_radau_product.py --degree {n} --out results", seed=None))
    args.out.mkdir(exist_ok=True, parents=True)
    write_rule(args.out / (key + ".json"), rule)
    print(key)


if __name__ == "__main__":
    main()
