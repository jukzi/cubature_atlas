"""Fit antipodal degree-nine designs on S^3 using homogeneous octics."""

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import dumps_rule
from scipy.spatial.distance import pdist
import numpy as np
from scipy.special import factorial, factorial2
from scipy.optimize import least_squares
from itertools import product

# On the unit sphere, multiplying by powers of the squared norm lifts all
# lower even moments to degree eight. Odd moments cancel by antipodality.
# The radial denominator for four coordinates is 4 * 6 * 8 * 10.
E = np.array([a for a in product(range(9), repeat=4) if sum(a) == 8])
scale = np.sqrt(40320 / factorial(E).prod(1))
b = np.prod(np.where(E == 0, 1, factorial2(E - 1)), axis=1) / 1920
b[(E % 2).any(1)] = 0


def solve(n, seed):
    def evals(z, jac=False):
        y = z.reshape(n, 4)
        r = np.linalg.norm(y, axis=1)
        x = y / r[:, None]
        p = x.T[:, :, None] ** np.arange(9)
        v = np.array([p[k][:, E[:, k]] for k in range(4)])
        if not jac:
            return scale * (v.prod(0).mean(0) - b)
        D = np.array(
            [
                np.delete(v, k, 0).prod(0) * p[k][:, E[:, k] - 1] * E[:, k]
                for k in range(4)
            ]
        )
        # Project the homogeneous derivative onto the unit tangent space.
        D -= 8 * x.T[:, :, None] * v.prod(0)
        return (D * scale / r[:, None] / n).transpose(2, 1, 0).reshape(len(E), -1)

    a = least_squares(
        evals,
        np.random.default_rng(seed).normal(size=n * 4),
        jac=lambda z: evals(z, True),
        max_nfev=180,
        gtol=None,
    )
    x = a.x.reshape(n, 4)
    x /= np.linalg.norm(x, axis=1)[:, None]
    nodes = np.vstack([x, -x])
    if np.max(np.abs(evals(x))) > 1e-14 or pdist(nodes).min() < 1e-7:
        return None
    return nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("Expected a positive pair count")
    nodes = solve(args.pairs, args.seed)
    if nodes is None:
        raise SystemExit("No accurate design found")
    script = "code/sphere3_design9.py"
    command = f"python {script} {args.pairs} {args.seed} --out results"
    args.out.mkdir(parents=True, exist_ok=True)
    count = len(nodes)
    for family, tag in [("equal_weights", "EQW"), ("theoretical_weights", "TW")]:
        name = f"CA-S3-09-{count}-PI-{tag}"
        rule = dict(
            id=name,
            domain="sphere3",
            degree=9,
            points=count,
            dimension=4,
            family=family,
            quality="PI",
            origin="found",
            status="proposed",
            method="Antipodal pairs fitted to homogeneous octics with uniform surface weights.",
            reproduce=dict(script=script, seed=args.seed, command=command),
            nodes=nodes.tolist(),
            weights=[2 * np.pi**2 / count] * count,
        )
        with (args.out / (name + ".json")).open("x", encoding="utf8") as stream:
            stream.write(dumps_rule(rule))


if __name__ == "__main__":
    main()
