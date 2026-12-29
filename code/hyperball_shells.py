"""Small fully symmetric PI cubatures for the four-dimensional unit ball."""

import argparse
import itertools
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import write_rule
from verify_4d import Tesseract, radial_moment


def shell(k):
    """Signed permutations of k equal nonzero coordinates on the unit sphere."""
    patterns = set(itertools.permutations([1] * k + [0] * (4 - k)))
    signs = itertools.product((-1, 1), repeat=4)
    rows = {tuple(a * b for a, b in zip(p, s)) for s in signs for p in patterns}
    return np.array(sorted(rows)) / math.sqrt(max(k, 1))


def fit(degree, shapes, equal, seed):
    """Solve invariant moments in the squared radii and total masses."""
    shells = [shell(k) for k in shapes]
    powers = np.array(Tesseract(degree).exps)
    orders = powers.sum(axis=1) // 2
    target = np.array([float(radial_moment(tuple(map(int, a)), False)) for a in powers])
    columns = [np.prod(x[:, None, :] ** powers, axis=-1).mean(axis=0) for x in shells]
    scale = np.column_stack(columns) / target[:, None]
    counts = np.array(list(map(len, shells)))
    active = np.flatnonzero(shapes)
    rng = np.random.default_rng(seed)

    def decode(u):
        radii = np.zeros(len(shells))
        radii[active] = u[:len(active)]
        masses = counts / counts.sum() if equal else u[len(active):]
        return radii, masses

    def residual(u):
        r, w = decode(u)
        return (scale * r ** orders[:, None]) @ w - 1

    def jacobian(u):
        r, w = decode(u)
        slopes = orders[:, None] * r ** np.maximum(orders[:, None] - 1, 0)
        dr = (scale * slopes * w)[:, active]
        return dr if equal else np.column_stack([dr, scale * r ** orders[:, None]])

    for _ in range(10):
        start = rng.uniform(.1, .95, len(active))
        if not equal:
            start = np.r_[start, rng.dirichlet(np.ones(len(shells)))]
        if len(start) and np.max(abs(residual(start))) >= 5e-14:
            start = np.clip(start, 1e-6, 1 - 1e-6)
            start = least_squares(residual, start, jac=jacobian, bounds=(1e-6, 1 - 1e-6),
                                  gtol=1e-14, max_nfev=200).x
        if np.max(abs(residual(start))) < 5e-14:
            r, w = decode(start)
            nodes = np.vstack([math.sqrt(v) * s for v, s in zip(r, shells)])
            weights = np.repeat(w / counts, counts) * (math.pi ** 2 / 2)
            if len(np.unique(nodes.round(9), axis=0)) == len(nodes):
                return nodes, weights
    raise ValueError("No positive interior fit for these shells")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("shells", help="One digit per shell, from 0 (centre) to 4 (diagonals)")
    parser.add_argument("--equal", action="store_true")
    parser.add_argument("--seed", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.degree < 1 or not args.shells or set(args.shells) - set("01234"):
        parser.error("Choose a positive degree and a non-empty sequence of digits 0–4")
    nodes, weights = fit(args.degree, list(map(int, args.shells)), args.equal, args.seed)
    tag = "EQW" if args.equal else "MSYM"
    key = f"CA-B4-{args.degree:02d}-{len(nodes)}-PI-{tag}"
    script = "code/hyperball_shells.py"
    command = f"python {script} {args.degree} {args.shells} --seed {args.seed} --out results"
    if args.equal:
        command += " --equal"
    rule = dict(id=key, domain="hyperball", dimension=4, degree=args.degree,
                family="equal_weights" if args.equal else "minimal_fully_symmetric",
                points=len(nodes), quality="PI", origin="found", status="proposed",
                symmetry="full", nodes=nodes.tolist(), weights=weights.tolist(),
                method="Fit invariant moments on signed permutation shells of B4.",
                reproduce=dict(script=script, seed=args.seed, command=command))
    args.out.mkdir(exist_ok=True, parents=True)
    write_rule(args.out / (key + ".json"), rule)


if __name__ == "__main__":
    main()
