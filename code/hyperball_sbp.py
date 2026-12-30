"""Small analytic boundary-collocated quadratures of the unit 4-ball."""
import argparse
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import write_rule


def construct(degree):
    """B4 orbits with independently positive S3 trace weights.

    The normalized radial moments in t=r^2 are 2/(k+2).
    At degree three, mass 2/3 is on the axes at t=1 and 1/3 at zero.
    At degree five, mass 1/3 is on the boundary and 2/3 at t=1/2.
    Boundary axes and diagonal vertices each have mass 1/6; interior
    diagonal vertices provide the remaining mass. Exact even monomials
    x_i^2, x_i^4, x_i^2 x_j^2 follow from these masses.
    """
    axes = np.vstack([np.eye(4), -np.eye(4)])
    corners = np.array(list(product((-0.5, 0.5), repeat=4)))
    if degree == 1:
        X = axes
        W = np.full(8, 1/8)
    elif 2 <= degree <= 3:
        X = np.vstack([axes, np.zeros((1, 4))])
        W = np.r_[np.full(8, 1/12), 1/3]
    elif 4 <= degree <= 5:
        X = np.vstack([axes, corners, corners/np.sqrt(2)])
        W = np.r_[np.full(8, 1/48), np.full(16, 1/96), np.full(16, 1/24)]
    elif 6 <= degree <= 7:
        # The axes and corners form a 24-cell, while the two-coordinate
        # edge directions form its dual. Their equal mixture is an S3
        # 7-design. Use the first 24-cell alone at squared radius 3/5.
        # All six masses below are rational and positive. In particular,
        # the two boundary 24-cells have different *volume* masses;
        # independent equal surface weights provide degree seven traces.
        edges = np.array([s[0]*np.eye(4)[i] + s[1]*np.eye(4)[j]
                          for i, j in combinations(range(4), 2)
                          for s in product((-1, 1), repeat=2)])/np.sqrt(2)
        X = np.vstack([axes, edges, corners, np.zeros((1, 4)),
                       np.sqrt(3/5)*axes, np.sqrt(3/5)*corners])
        W = np.r_[np.full(8, 1/480), np.full(24, 1/120),
                  np.full(16, 1/480), 1/18, np.full(8, 25/864),
                  np.full(16, 25/864)]
    else:
        raise ValueError("supported degrees are 1 to 7")
    return X, W*(np.pi**2/2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, choices=range(1, 8), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    X, W = construct(args.degree)
    n = len(X)
    key = f"CA-B4-{args.degree:02d}-{n}-PI-SBP"
    script = "code/hyperball_sbp.py"
    rule = dict(id=key, domain="hyperball", family="boundary_collocated",
                degree=args.degree, dimension=4, points=n, quality="PI",
                status="proposed", origin="found", symmetry="full",
                nodes=X.tolist(), weights=W.tolist(),
                method="Analytic B4 axis and diagonal orbits with a positive S3 boundary trace; radial moments in the squared radius; degree seven uses two dual 24-cells on the sphere and an interior 24-cell.",
                reproduce=dict(script=script, command=f"python {script} --degree {args.degree} --out results"))
    args.out.mkdir(parents=True, exist_ok=True)
    write_rule(args.out / (key+".json"), rule)
    print(key)


if __name__ == "__main__":
    main()
