"""Tesseract rules with prescribed density, fitted in angle coordinates."""

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import dumps_rule


def system(theta, exps, jac):
    """Return normalized Legendre moments and optionally their angle derivatives."""
    d = int(exps.max())
    x = np.cos(theta)
    s = np.sin(theta)
    rho = np.prod(s, axis=1)
    w = rho / rho.sum()
    p = np.ones((d + 1, 4, len(x)))
    dp = np.zeros_like(p)
    p[1] = x.T
    dp[1] = -s.T
    for k in range(2, d + 1):
        p[k] = ((2 * k - 1) * x.T * p[k - 1] - (k - 1) * p[k - 2]) / k
        dp[k] = (
            (2 * k - 1) * (x.T * dp[k - 1] - s.T * p[k - 1]) - (k - 1) * dp[k - 2]
        ) / k
    factors = [p[e, j] for j, e in enumerate(exps.T)]
    y = factors[0] * factors[1] * factors[2] * factors[3]
    r = y @ w
    if not jac:
        return r, x, w
    # Product rule plus the derivative of the normalized weight.
    J = np.empty((len(r), len(x), 4))
    for j, e in enumerate(exps.T):
        column = dp[e, j]
        for k in range(4):
            if k != j:
                column *= factors[k]
        J[:, :, j] = w * (column + (y - r[:, None]) * (x[:, j] / s[:, j]))
    return r, J.reshape(len(r), -1)


def fit(d, n, seed, initial=None):
    paired = d % 2 == 1
    exps = np.array(
        [
            e
            for e in product(range(d + 1), repeat=4)
            if 0 < sum(e) <= d and (not paired or sum(e) % 2 == 0)
        ]
    )
    z = (
        np.random.default_rng(seed).uniform(0.28, np.pi - 0.28, (n, 4))
        if initial is None
        else initial
    )
    mu = 1e-4
    for _ in range(150):
        r, J = system(z, exps, True)
        err = np.linalg.norm(r)
        if err < 1e-14:
            break
        H = J @ J.T
        for _ in range(15):
            step = -J.T @ solve(H + max(mu, 1e-14) * np.eye(len(r)), r, assume_a="pos")
            # Reflect steps across faces and keep the density strictly positive.
            trial = np.arccos(
                np.clip(np.cos(z + step.reshape(z.shape)), -0.99999, 0.99999)
            )
            if (
                np.all((trial > 1e-4) & (trial < np.pi - 1e-4))
                and np.linalg.norm(system(trial, exps, False)[0]) < err
            ):
                z = trial
                mu *= 0.35
                break
            mu *= 6
        else:
            break
    r, x, w = system(z, exps, False)
    print(f"degree={d} nodes={2*n if paired else n} residual={np.linalg.norm(r):.3e}", flush=True)
    if np.linalg.norm(r) < 2e-14:
        return z, w


def reduce_support(d, start, seed):
    """Odd degrees use pairs, counted once during optimization."""
    if d % 2 and start % 2:
        raise ValueError("Expected an even point count for antipodal pairs")
    result = fit(d, start // 2 if d % 2 else start, seed)
    if result is None:
        raise ValueError("Initial fit failed")
    while True:
        z, w = result
        for k in np.argsort(w)[:2] if len(w) > 1 else []:
            result = fit(d, len(z) - 1, seed, np.delete(z, k, axis=0))
            if result is not None:
                break
        else:
            break
    x = np.cos(z)
    if d % 2:
        return np.vstack([x, -x]), np.tile(w / 2, 2)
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
    script = "code/tesseract_density_fit.py"
    name = f"CA-C4-{d:02d}-{len(w)}-PI-TW"
    command = f"python {script} {d} {args.start} {args.seed} --out results"
    rule = dict(
        id=name,
        domain="tesseract",
        dimension=4,
        degree=d,
        points=len(w),
        family="theoretical_weights",
        quality="PI",
        origin="found",
        status="proposed",
        method="Damped fit of Legendre moments with density weights and repeated low-weight node deletion.",
        reproduce=dict(script=script, command=command, seed=args.seed),
        nodes=x.tolist(),
        weights=(w * 16).tolist(),
    )
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / (name + ".json")).open("x", encoding="utf8") as f:
        f.write(dumps_rule(rule))


if __name__ == "__main__":
    main()
