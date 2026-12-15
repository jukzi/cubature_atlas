"""Pull the outer nodes of an unsymmetric square rule inward along its family of rules.

A rule with more unknowns than moment equations lies on a family of rules. Each step moves
the node coordinates towards the box |x| <= 1 - margin by the smallest change that keeps all
moment equations satisfied to first order (minimum-norm step). The steps are tiny when the
family is nearly orthogonal to the wanted move, so many steps are needed. A last minimum-norm
Gauss-Newton polish brings the residual to the rounding level. Deterministic, no random numbers.

Input: the .npy file of code/square_soft_mode_search.py (rows x, y, w). Output: .npy file.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from square_elim import Problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rule", type=Path)
    parser.add_argument("degree", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--margin", type=float, default=3e-4)
    parser.add_argument("--steps", type=int, default=2500)
    args = parser.parse_args()
    rows = np.load(args.rule)
    n = len(rows)
    problem = Problem(args.degree, False)
    x = np.r_[rows[:, :2].ravel(), rows[:, 2]]
    k = 2 * n
    for step in range(args.steps):
        r = problem.residual(x, n, False)
        jac = problem.jacobian(x, n, False)
        move = np.zeros_like(x)
        move[:k] = np.clip(x[:k], -(1 - args.margin), 1 - args.margin) - x[:k]
        lam = np.linalg.lstsq(jac @ jac.T, -(r + jac @ move), rcond=1e-14)[0]
        x = x + move + jac.T @ lam
        if step % 50 == 0:
            print(step, np.linalg.norm(r), abs(x[:k]).max(), x[k:].min(), flush=True)
        if abs(move[:k]).max() < 1e-12:
            break
    for step in range(6):
        r = problem.residual(x, n, False)
        jac = problem.jacobian(x, n, False)
        x = x + jac.T @ np.linalg.lstsq(jac @ jac.T, -r, rcond=1e-14)[0]
    r = problem.residual(x, n, False)
    print("final residual", np.linalg.norm(r), "radius", abs(x[:k]).max(), "min weight", x[k:].min())
    np.save(args.out, np.c_[x[:k].reshape(-1, 2), x[k:]])


if __name__ == "__main__":
    main()
