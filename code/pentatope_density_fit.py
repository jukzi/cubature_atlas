"""Fit homogeneous barycentric moments with prescribed pentatope weights."""

import argparse
from pathlib import Path
import numpy as np
from math import factorial, prod
from itertools import product
from scipy.special import softmax
from scipy.linalg import solve
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import dumps_rule


def fit(d, n, seed, initial=None):
    """Degree d in all five coordinates includes lower orders since they sum to one."""
    E = np.array(
        [(*a, d - sum(a)) for a in product(range(d + 1), repeat=4) if sum(a) <= d]
    )
    # Scale by the inverse exact uniform expectations.
    inv = np.array([factorial(d + 4) / (24 * prod(map(factorial, e))) for e in E])

    def evaluate(z, jac):
        x = softmax(np.c_[z, np.zeros(len(z))], axis=1)
        g = np.sqrt(x.prod(1))
        w = g / g.sum()
        y = np.exp(np.log(x) @ E.T) * inv
        r = w @ y
        if not jac:
            return r - 1, x, w
        # Differentiate the softmax coordinates and the normalized density together.
        J = np.array(
            [
                (
                    y * (E[:, k] + 0.5)
                    - (d + 2.5) * x[:, k, None] * y
                    - (0.5 - 2.5 * x[:, k, None]) * r
                )
                * w[:, None]
                for k in range(4)
            ]
        )
        return r - 1, J.transpose(2, 1, 0).reshape(len(E), -1).copy()

    if initial is None:
        x = np.random.default_rng(seed).dirichlet([0.65] * 5, size=n)
        z = np.log(x[:, :4] / x[:, 4:])
    else:
        z = initial
    mu = 0.0001
    for it in range(300):
        r, J = evaluate(z, True)
        err = np.linalg.norm(r)
        if err < 5e-14:
            break
        # Damping handles the redundant constant equation.
        H = J @ J.T
        for _ in range(12):
            step = -J.T @ solve(H + max(mu, 1e-14) * np.eye(len(r)), r, assume_a="pos")
            trial = z + step.reshape(z.shape)
            if np.linalg.norm(evaluate(trial, False)[0]) < err:
                z = trial
                mu *= 0.35
                break
            mu *= 6
        else:
            break
    r, x, w = evaluate(z, False)
    if np.linalg.norm(r) < 2e-13 and w.min() > 1e-7:
        return x, w


def reduce_support(d, n, seed):
    """Refit after deleting either of the two lightest nodes, stopping on failure."""
    result = fit(d, n, seed)
    if result is None:
        raise ValueError("Initial fit failed")
    while True:
        x, w = result
        if len(w) == 1:
            return x, w
        for k in np.argsort(w)[:2]:
            y = np.delete(x, k, axis=0)
            result = fit(d, len(y), seed, np.log(y[:, :4] / y[:, 4:]))
            if result is not None:
                break
        else:
            return x, w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("start", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    d = args.degree
    if min(d, args.start) < 1:
        parser.error("Degree and starting count must be positive")
    x, w = reduce_support(d, args.start, args.seed)
    script = "code/pentatope_density_fit.py"
    name = f"CA-T4-{d:02d}-{len(w)}-PI-TW"
    command = f"python {script} {d} {args.start} {args.seed} --out results"
    rule = dict(
        id=name,
        domain="pentatope",
        dimension=4,
        degree=d,
        points=len(w),
        family="theoretical_weights",
        quality="PI",
        origin="found",
        status="proposed",
        method="Damped fit of normalized homogeneous barycentric moments with density weights and repeated low-weight node deletion.",
        reproduce=dict(script=script, command=command, seed=args.seed),
        nodes=x[:, :4].tolist(),
        weights=(w / 24).tolist(),
    )
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / (name + ".json")).open("x", encoding="utf8") as f:
        f.write(dumps_rule(rule))


if __name__ == "__main__":
    main()
