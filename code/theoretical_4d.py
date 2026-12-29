"""Fit scaled nonconstant moments on the pentatope or tesseract."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax
from itertools import product
from math import factorial as fac, prod


def solve(simplex, d, n, seed, initial=None):
    """Eliminate weights by normalization and fit all nonconstant moments."""
    E = np.array([e for e in product(range(d + 1), repeat=4) if 0 < sum(e) <= d])
    # Antipodal pairs satisfy every odd moment without solving for it.
    paired = not simplex and d % 2 == 1 and n % 2 == 0
    if paired:
        E = E[E.sum(axis=1) % 2 == 0]
    t = np.array(
        [
            (
                24 * prod(map(fac, e)) / fac(4 + sum(e))
                if simplex
                else prod(1 / (i + 1) if i % 2 == 0 else 0 for i in e)
            )
            for e in E
        ]
    )
    scale = 1 / np.maximum(np.abs(t), 0.001) if simplex else np.ones(len(E))

    def calc(z, mode):
        z = z.reshape(-1, 4)
        if simplex:
            l = softmax(np.c_[z, np.zeros(len(z))], axis=1)
            x = l[:, :4]
            g = np.sqrt(l.prod(1))
        else:
            x = np.tanh(z)
            g = np.sqrt((1 - x * x).prod(1))
        w = g / g.sum()
        if mode == 2:
            return x, w
        y = np.prod(x[:, None, :] ** E, axis=2)
        r = w @ y
        if mode == 0:
            return (r - t) * scale
        if simplex:
            J = y[:, :, None] * (E - x[:, None, :] * E.sum(1)[:, None]) + (y - r)[
                :, :, None
            ] * (0.5 - 2.5 * x[:, None, :])
        else:
            J = (
                np.prod(
                    x[:, None, None, :]
                    ** np.maximum(E[:, None, :] - np.eye(4, dtype=int), 0),
                    axis=-1,
                )
                * E
                * (1 - x * x)[:, None, :]
                - (y - r)[:, :, None] * x[:, None, :]
            )
        return (J * w[:, None, None]).transpose(1, 0, 2).reshape(len(t), -1) * scale[
            :, None
        ]

    if initial is None:
        z = np.random.default_rng(seed).normal(size=(n // 2 if paired else n) * 4)
    elif simplex:
        # Invert softmax relative to the omitted barycentric coordinate.
        z = np.log(initial / (1 - initial.sum(axis=1, keepdims=True))).ravel()
    else:
        z = np.arctanh(initial).ravel()
    res = least_squares(
        lambda z: calc(z, 0),
        z,
        jac=lambda z: calc(z, 1),
        max_nfev=450 if initial is None else 110,
        gtol=1e-14,
        ftol=None,
        xtol=1e-14,
    )
    # Polish small residuals by minimum-norm corrections.
    z = res.x
    for _ in range(4):
        residual = calc(z, 0)
        if np.linalg.norm(residual) > 1e-6:
            break
        z = z - np.linalg.lstsq(calc(z, 1), residual, rcond=1e-12)[0]
    x, w = calc(z, 2)
    if paired:
        x = np.vstack((x, -x))
        w = np.tile(w / 2, 2)
    if not np.linalg.norm(calc(z, 0)) < 2e-14 or not w.min() > 1e-6:
        raise ValueError("No converged interior rule")
    return x, w * (1 / 24 if simplex else 16)


def main():
    import argparse
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from rule_io import dumps_rule

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("pentatope", "tesseract"))
    parser.add_argument("degree", type=int)
    parser.add_argument("points", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--out", type=Path, help="directory for new JSON files")
    a = parser.parse_args()
    simplex = a.domain == "pentatope"
    x, w = solve(simplex, a.degree, a.points, a.seed)
    symbol = "T4" if simplex else "C4"
    name = f"CA-{symbol}-{a.degree:02d}-{a.points}-PI-TW"
    command = f"python code/theoretical_4d.py {a.domain} {a.degree} {a.points} {a.seed}"
    rule = dict(
        id=name,
        domain=a.domain,
        family="theoretical_weights",
        dimension=4,
        degree=a.degree,
        points=a.points,
        quality="PI",
        origin="found",
        status="proposed",
        method="Least squares on scaled monomial moments with density-normalized weights and interior coordinates.",
        reproduce=dict(script="code/theoretical_4d.py", seed=a.seed, command=command),
        nodes=x.tolist(),
        weights=w.tolist(),
    )
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        rule["reproduce"]["command"] += " --out results"
        with (a.out / (name + ".json")).open("x", encoding="utf8") as stream:
            stream.write(dumps_rule(rule))
    else:
        print(dumps_rule(rule), end="")


if __name__ == "__main__":
    main()
