"""Evaluate the staggered Gaussian latitude formula in Prestin–Roşca (2006)."""

import argparse
import math
from pathlib import Path
import sys
import numpy as np
from scipy.special import roots_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from add_interpolation import interpolation_metrics, memory_budget
from build_atlas import moment_residual, margin
from rule_io import dumps_rule

SOURCE = (
    "J. Prestin and D. Roşca, On some cubature formulas on the sphere, J. Approx. Theory 142 (2006), 1–19, Theorem 7, DOI 10.1016/j.jat.2006.02.001. "
    "D. Roşca, On the degree of exactness of some positive cubature formulas on the sphere, Automation Computers Applied Mathematics 15(1) (2006), 7–11, Proposition 1.1 and formula (1), https://users.utcluj.ro/~drosca/ACAM15%281%29200620.PDF. "
    "Independent evaluation of the mathematical formula; no source code or numerical tables transcribed."
)


def formula(degree):
    if degree % 2 or degree < 2:
        raise ValueError("degree must be positive and even")
    z, w = roots_legendre(degree)
    z, w = z[::-1], w[::-1]  # paper orders colatitudes from north to south
    k = np.arange(1, degree + 1)
    nodes = []
    weights = []
    for i, (zz, ww) in enumerate(zip(z, w)):
        th = (2 * k - (i % 2)) * math.pi / degree
        r = math.sqrt(1 - zz * zz)
        nodes.extend(
            np.c_[r * np.cos(th), r * np.sin(th), np.full(degree, zz)].tolist()
        )
        weights.extend([2 * math.pi * ww / degree] * degree)
    return np.array(nodes), np.array(weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", nargs="+", type=int, default=list(range(4, 21, 2)))
    parser.add_argument("--reference", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for q in args.degrees:
        X, W = formula(q)
        metric = interpolation_metrics("sphere", X, memory_budget())
        res = moment_residual("sphere", q, X, W)
        next_res = moment_residual("sphere", q + 1, X, W)
        if not (
            res <= 1e-11
            and next_res > 1e-11
            and metric["degree"] == q - 1
            and min(W) > 0
            and margin("sphere", X) >= -1e-12
        ):
            raise ValueError(f"validation failed for q{q}: {res}, {next_res}, {metric}")
        rid = f"CA-S2-{q:02d}-{q*q}-PI-PR06"
        d = dict(
            id=rid,
            family="prestin_rosca_2006",
            domain="sphere",
            dimension=3,
            degree=q,
            points=q * q,
            quality="PI",
            origin="literature",
            status="proposed",
            author="Jürgen Prestin and Daniela Roşca",
            reference=args.reference,
            source=SOURCE,
            license='Original publication terms; independently evaluated mathematical formula, not copied publication text, software or tables.',
            method="Independent numerical evaluation of the analytic formula: even M Gaussian latitudes, M equispaced azimuths on each circle, alternating half-spacing between consecutive circles; each latitude carries its Gauss–Legendre weight divided among the M points and multiplied by 2π. All weights positive. Polynomial cubature degree M, interpolation degree M−1.",
            interpolation=metric,
            nodes=X.tolist(),
            weights=W.tolist(),
        )
        (args.out / (rid + ".json")).write_text(dumps_rule(d), encoding="utf8")
        print(
            rid,
            "residual",
            res,
            "next",
            next_res,
            "interpolation",
            metric,
            "min-weight",
            min(W),
            "margin",
            margin("sphere", X),
            flush=True,
        )


if __name__ == "__main__":
    main()
