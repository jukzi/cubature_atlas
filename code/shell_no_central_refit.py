"""Repair degree-seven spherical-shell NO rules using antipodal pairs and a negative centre."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import orbit_domain_proof as orbit
from rule_io import load_rule, dumps_rule, with_symmetry


def repair(args):
    # The original 29-node rule consists of 14 antipodal pairs and a dummy
    # zero-weight node. Remove that node; it does not certify a negative weight.
    source = load_rule(args.source)
    A = np.c_[source["nodes"], source["weights"]]
    A = A[np.abs(A[:, 3]) > 1e-10]
    used = set()
    reps = []
    for i, row in enumerate(A):
        if i in used:
            continue
        j = np.argmin(np.linalg.norm(A[:, :3] + row[:3], axis=1))
        if i == j or np.linalg.norm(A[j, :3] + row[:3]) > 1e-9:
            raise ValueError("Source must consist of antipodal pairs after removal")
        used.update((i, j))
        reps.append(np.r_[(row[:3] - A[j, :3]) / 2, (row[3] + A[j, 3]) / 2])
    B = np.array(reps)
    rng = np.random.default_rng(args.seed)
    if args.points == 31:
        i = np.argmax(B[:, 3])
        B = np.vstack([B, B[i].copy()])
        B[i, 3] /= 2
        B[-1, 3] /= 2
        B[-1, :3] += rng.normal(0, 0.05, 3)
    if 2 * len(B) + 1 != args.points:
        raise ValueError("Wrong number of pairs")
    e = np.array(
        [
            (a, b, c)
            for a in range(8)
            for b in range(8 - a)
            for c in range(8 - a - b)
            if (a + b + c) % 2 == 0
        ]
    )
    moment = np.array([float(orbit.shell_moment(tuple(k))) * np.pi for k in e])
    G = np.array(
        [[float(orbit.shell_moment(tuple(i + j))) * np.pi for j in e] for i in e]
    )
    v, U = eigh(G)
    T = (U / np.sqrt(v)).T
    centre = np.prod(0.0**e, axis=1)

    def evaluate(y, jac=False):
        z = y.reshape(-1, 4)
        x, w = z[:, :3], z[:, 3]
        M = np.prod(x[None, :, :] ** e[:, None, :], axis=2)
        if not jac:
            return T @ (2 * M @ w + centre * args.centre_weight - moment)
        cols = []
        for k in range(3):
            ep = e.copy()
            ep[:, k] = np.maximum(ep[:, k] - 1, 0)
            cols.append(
                2 * e[:, k, None] * np.prod(x[None, :, :] ** ep[:, None, :], axis=2) * w
            )
        return T @ np.stack([*cols, 2 * M], axis=2).reshape(len(e), -1)

    sol = least_squares(
        evaluate,
        B.ravel(),
        jac=lambda y: evaluate(y, True),
        max_nfev=250,
        gtol=1e-13,
        ftol=1e-13,
        xtol=1e-13,
    )
    z = sol.x.reshape(-1, 4)
    A = np.vstack([z, np.c_[-z[:, :3], z[:, 3]], [0, 0, 0, args.centre_weight]])
    norm = np.linalg.norm(sol.fun)
    if norm >= 1e-11 or np.min(pdist(A[:, :3])) <= 1e-5:
        raise RuntimeError(f"No valid refit: {norm:.6g}")
    raw = load_rule(args.target)
    raw["nodes"] = A[:, :3].tolist()
    raw["weights"] = A[:, 3].tolist()
    raw["method"] = (
        "Antipodal warm start with strictly negative fixed central node and whitened moment refit. "
        + raw["method"]
    )
    raw["reproduce"]["command"] += (
        " && python code/shell_no_central_refit.py"
        f" --source {args.source} --target {args.target}"
        f" --points {args.points} --seed {args.seed}"
        f" --centre-weight {args.centre_weight} --out {args.out}"
    )
    raw = with_symmetry(raw)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / (raw["id"] + ".json")).write_text(dumps_rule(raw))
    print("FIT", raw["id"], norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--points", type=int, choices=[29, 31], required=True)
    parser.add_argument("--seed", type=int, default=29431)
    parser.add_argument("--centre-weight", type=float, default=-0.01)
    parser.add_argument("--out", type=Path, required=True)
    repair(parser.parse_args())


if __name__ == "__main__":
    main()
