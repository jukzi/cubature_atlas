"""Find positive-weight pyramid rules allowing nodes outside the domain."""

import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pyramid import margin, moment
from atlas_symmetry import rule_symmetry_key

SCRIPT = "code/pyramid_po.py"


@lru_cache(maxsize=1)
def basis(n):
    """Whiten monomial errors using the exact moment Gram matrix rounded to float."""
    exps = np.array([a for a in product(range(n+1), repeat=3) if sum(a) <= n])
    table = np.zeros([2*n+1]*3)
    for a in product(range(2*n+1), repeat=3):
        if sum(a) <= 2*n:
            table[a] = float(moment(*a))
    gram = table[tuple((exps[:, None] + exps).T)]
    factor = np.linalg.cholesky(gram)
    transform = solve_triangular(factor, np.eye(len(exps)), lower=True)
    return exps, table[tuple(exps.T)], transform


def orbit_matrix(count, symmetry, fixed):
    """Expand free coordinates and weight roots as mirror or half-turn pairs."""
    if symmetry == "none":
        return None
    if not 0 <= fixed <= count or (count-fixed) % 2:
        raise ValueError("Invalid number of fixed points")
    pairs = (count-fixed)//2
    signs = [-1, -1 if symmetry == "half" else 1, 1, 1]
    columns = []
    for axis, sign in enumerate(signs):
        start = axis*count
        for i in range(fixed+pairs):
            col = np.zeros(4*count)
            if i < fixed and sign == -1:
                continue
            col[start+i] = 1
            if i >= fixed:
                col[start+i+pairs] = sign
            columns.append(col)
    return np.array(columns).T


def solve(n, count, seed, symmetry, fixed):
    rng = np.random.default_rng(seed)
    exps, exact, transform = basis(n)
    i, j, k = exps.T
    # For a uniform volume sample, P(1-z <= h) = h^3.
    h = np.cbrt(rng.random(count))
    start = np.vstack([rng.uniform(-1, 1, (2, count))*h, 1-h,
                       np.full(count, np.sqrt(4/(3*count)))])
    expand = orbit_matrix(count, symmetry, fixed)
    if expand is not None:
        start = start.ravel()[np.argmax(expand, axis=0)]
    powers = np.arange(n+1)[:, None]

    def evaluate(v, jac=False):
        if expand is not None:
            v = expand @ v
        coords = v.reshape(4, count)
        s = coords[3]
        w = s*s
        X, Y, Z = coords[:3, None, :]**powers
        xyz = X[i]*Y[j]*Z[k]
        if not jac:
            return transform @ (xyz @ w - exact)
        dx = i[:, None]*X[i-1]*Y[j]*Z[k]
        dy = j[:, None]*X[i]*Y[j-1]*Z[k]
        dz = k[:, None]*X[i]*Y[j]*Z[k-1]
        grad = transform @ np.hstack([dx*w, dy*w, dz*w, xyz*(2*s)])
        return grad if expand is None else grad @ expand

    method = "lm" if 4*count <= len(exps) else "trf"
    result = least_squares(evaluate, start.ravel(), jac=lambda v: evaluate(v, True),
                           method=method, max_nfev=240, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    err = max(abs(result.fun))
    final = result.x if expand is None else expand @ result.x
    nodes = final.reshape(4, count).T.copy()
    nodes[:, 3] **= 2
    return nodes, err


def run(n, count, seed, out, group, fixed):
    nodes, err = solve(n, count, seed, group, fixed)
    distance = min(margin(*p) for p in nodes[:, :3])
    print(n, count, seed, "%.3g %.4g %.4g" % (err, distance, min(nodes[:, 3])), flush=True)
    if not np.isfinite(err) or err > 1e-10 or min(nodes[:, 3]) <= 0:
        return
    quality = "PO" if distance < -1e-12 else "PI"
    name = f"CA-P3-{n:02d}-{count}-{quality}-MPC"
    symmetry = rule_symmetry_key(dict(domain="pyramid", nodes=nodes[:, :3], weights=nodes[:, 3]))
    rule = dict(id=name, family="minimal_pointcount_for_degree_n_"+quality,
                domain="pyramid", dimension=3, degree=n, points=count, quality=quality,
                symmetry=symmetry, origin="found", author="OpenAI Codex (AI-assisted)",
                method=f"Seeded pyramid starts (symmetry constraint: {group}, fixed nodes: {fixed}). "
                       "Nonlinear least squares with unrestricted node locations, squared weights "
                       "and Cholesky-whitened monomial residuals.",
                reproduce=dict(script=SCRIPT, seed=seed,
                               command=f"OPENBLAS_NUM_THREADS=1 python {SCRIPT} {n} {count} {seed} "
                                       f"--group {group} --fixed {fixed} --out results"),
                residual_reported=float(err), nodes=nodes.tolist())
    directory = out / f"{group}-{fixed}" / str(seed)
    directory.mkdir(exist_ok=True, parents=True)
    (directory / (name+".json")).write_text(json.dumps(rule, indent=1)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("points", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--starts", type=int, default=1)
    parser.add_argument("--group", choices=["none", "mirror", "half"], default="none")
    parser.add_argument("--fixed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for seed in range(args.seed, args.seed+args.starts):
        run(args.degree, args.points, seed, args.out, args.group, args.fixed)
