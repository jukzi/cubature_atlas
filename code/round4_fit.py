"""Fit compact four-ball rules in an orthonormal monomial basis.

Odd degrees use antipodal pairs and an optional central node. Even degrees
use fully independent nodes. Direct weights allow signed solutions. A soft
wall is optional for obtaining interior solutions.
"""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import write_rule


def moments(exponents):
    """Integrate monomials against uniform probability on the 4-ball."""
    odd = (exponents % 2).any(axis=-1)
    logs = gammaln((exponents + 1) / 2).sum(axis=-1)
    logs -= gammaln(exponents.sum(axis=-1) / 2 + 3)
    return np.where(odd, 0, np.exp(logs) * 2 / np.pi**2)


class Fit:
    def __init__(self, degree, count, radius2=1.0):
        self.radius2 = radius2
        self.paired = degree % 2 == 1
        self.center = self.paired and count % 2 == 1
        self.size = count // 2 if self.paired else count
        self.degree = degree
        self.exps = np.array([
            np.bincount(indices, minlength=4)
            for k in range(0, degree + 1, 2 if self.paired else 1)
            for indices in combinations_with_replacement(range(4), k)
        ])
        self.target = moments(self.exps)
        gram = moments(self.exps[:, None] + self.exps)
        self.transform = solve_triangular(np.linalg.cholesky(gram), np.eye(len(gram)), lower=True)

    def evaluate(self, q, wall, derivative=False):
        data = q[:5*self.size].reshape(-1, 5)
        x = data[:, :4]
        w = data[:, 4]
        powers = np.ones((4, self.degree+1, self.size))
        for k in range(self.degree):
            powers[:, k+1] = powers[:, k] * x.T
        factors = powers[np.arange(4)[:, None], self.exps.T]
        values = factors.prod(axis=0)
        if derivative:
            jac = np.empty((len(self.exps), len(q)))
            if self.center:
                jac[:, -1] = 0
                jac[0, -1] = 1
            block = jac[:, :5*self.size].reshape(len(self.exps), self.size, 5)
            block[:, :, 4] = values
            for j in range(4):
                exponent = self.exps[:, j]
                grad = exponent[:, None] * powers[j, np.maximum(0, exponent-1)]
                for k in range(4):
                    if k != j:
                        grad *= factors[k]
                block[:, :, j] = grad * w
            result = self.transform @ jac
        else:
            residual = values @ w - self.target
            if self.center:
                residual[0] += q[-1]
            result = self.transform @ residual
        if wall:
            excess = np.sum(x*x, axis=1) - self.radius2
            if derivative:
                rows = np.zeros((self.size, len(q)))
                diagonal = 5*np.arange(self.size)
                for k in range(4):
                    rows[np.arange(self.size), diagonal+k] = 2*x[:, k]*(excess > 0)
                return np.vstack((result, rows * wall))
            return np.r_[result, wall * np.maximum(0, excess)]
        return result

    def solve(self, rng, wall, limit, floor=None):
        x = rng.normal(size=(self.size, 4))
        x /= np.linalg.norm(x, axis=1)[:, None]
        x *= rng.random((self.size, 1))**0.25
        q = np.column_stack((x, np.full(len(x), 1 / self.size))).ravel()
        if self.center:
            q = np.r_[q, 0.05]
        # Apply a lower bound only to masses, including the optional origin.
        lower = np.full_like(q, -np.inf)
        if floor is not None:
            lower[4::5] = floor
            if self.center:
                lower[-1] = floor
        result = least_squares(self.evaluate, q, args=(wall,), bounds=(lower, np.inf),
                               jac=lambda z, w: self.evaluate(z, w, True),
                               max_nfev=limit, gtol=1e-13, xtol=1e-13, ftol=1e-13)
        data = result.x[:5*self.size].reshape(-1, 5)
        x = data[:, :4]
        w = data[:, 4]
        if self.paired:
            x = np.vstack((x, -x))
            w = np.r_[w, w] / 2
        if self.center:
            x = np.vstack((x, np.zeros(4)))
            w = np.r_[w, result.x[-1]]
        return x, w * (np.pi**2 / 2), abs(result.fun).max()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--starts", type=int, default=1)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--wall", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--radius2", type=float, default=1.0, help="Soft upper bound on squared radius")
    parser.add_argument("--floor", type=float, help="Minimum normalized mass per node or antipodal pair")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fit = Fit(args.degree, args.count, args.radius2)
    for seed in range(args.seed, args.seed + args.starts):
        x, w, residual = fit.solve(np.random.default_rng(seed), args.wall, args.limit, args.floor)
        margin = 1 - np.max(np.linalg.norm(x, axis=1))
        quality = ("P" if min(w) > 0 else "N") + ("I" if margin >= -1e-12 else "O")
        print(args.degree, len(w), seed, quality, residual, margin, min(w), flush=True)
        if residual > 1e-12 or min(abs(w)) < 1e-9:
            continue
        tag = "MPC" + (quality if quality.startswith("N") else "")
        rule_id = f"CA-B4-{args.degree:02d}-{len(w)}-{quality}-{tag}"
        command = (f"python code/round4_fit.py {args.degree} {len(w)} --seed {seed} "
                   f"--wall {args.wall} --radius2 {args.radius2} --limit {args.limit} --out results")
        if args.floor is not None:
            command += f" --floor {args.floor}"
        rule = dict(id=rule_id, domain="hyperball", dimension=4, degree=args.degree,
                    points=len(w), quality=quality, origin="found", status="proposed",
                    author="OpenAI Codex (AI-assisted)",
                    family="minimal_pointcount_for_degree_n_" + quality,
                    method="Whitened 4-ball moments, analytic Jacobian and trust-region least squares.",
                    reproduce=dict(script="code/round4_fit.py", command=command, seed=seed),
                    nodes=x.tolist(), weights=w.tolist())
        write_rule(args.out / (rule_id + ".json"), rule)


if __name__ == "__main__":
    main()
