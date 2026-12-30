"""Continue a hyperball equal-weight rule to sqrt(1-r^2) theoretical weights."""

import argparse, math, sys, time
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular, cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist, cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_atlas as atlas
from rule_io import load_rule, write_rule


def search(n, source, seed, seconds, out, free=False):
    rng = np.random.default_rng(seed)
    end = time.monotonic() + seconds
    S = load_rule(source)
    X = np.asarray(S["nodes"])
    N = len(X)
    # Match nearest antipodal pair and release any source symmetry beyond central.
    X0 = []
    pool = list(range(N))
    while len(pool) > 1:
        i = pool.pop(0)
        j = min(pool, key=lambda j: np.linalg.norm(X[i] + X[j]))
        pool.remove(j)
        X0.append((X[i] - X[j]) / 2)
    if not free and pool and np.linalg.norm(X[pool[0]]) > 1e-4:
        return
    Y = np.array(X0)
    center = N % 2
    if free:
        Y = X.copy()
        center = 0
    mult = 1 if free else 2
    weighted = S["family"] not in ("equal_weights", "theoretical_weights")
    if weighted and not free:
        raise ValueError("use --free for variable-weight warm starts")
    original_w = np.array(S["weights"]) / np.mean(S["weights"])
    E, target = atlas.monomials("hyperball", n)
    keep = (E.sum(1) > 0) & ((E.sum(1) % 2 == 0) | free)
    E = E[keep]
    target = target[keep] / atlas.VOL["hyperball"]
    powers, mom = atlas.monomials("hyperball", 2 * n)
    table = np.zeros((2 * n + 1,) * 4)
    table[tuple(powers.T)] = mom / atlas.VOL["hyperball"]
    G = table[tuple((E[:, None] + E).transpose(2, 0, 1))] - target[:, None] * target
    A = solve_triangular(np.linalg.cholesky(G), np.eye(len(E)), lower=True)

    def calc(v, alpha, jac):
        z = v.reshape(-1, 4)
        R = np.sqrt(1 + (z * z).sum(1))
        y = z / R[:, None]
        # paired nodes have the same weight; center contributes zero to every nonconstant equation.
        rho = R ** (-alpha)
        if weighted and alpha < 1:
            rho *= original_w ** (1 - alpha)
        den = mult * rho.sum() + center
        w = mult * rho / den
        P = np.empty((4, n + 1, len(y)))
        P[:, 0] = 1
        for k in range(1, n + 1):
            P[:, k] = P[:, k - 1] * y.T
        B = [P[k, E[:, k]] for k in range(4)]
        M = B[0] * B[1] * B[2] * B[3]
        b = M @ w
        if not jac:
            return A @ (b - target)
        J = np.empty((len(E), len(y), 4))
        for k in range(4):
            v = P[k, np.maximum(E[:, k] - 1, 0)] * E[:, k, None] * w
            for j in range(4):
                if j != k:
                    v = v * B[j]
            J[:, :, k] = v
        J = (J - (J * y[None]).sum(2, keepdims=True) * y[None]) / R[None, :, None]
        J -= ((M - b[:, None]) * w)[:, :, None] * (alpha * z / (R * R)[:, None])[None]
        return A @ J.reshape(len(E), -1)

    def fit(y, alpha, steps=80):
        v = (y / np.sqrt(np.maximum(1e-9, 1 - (y * y).sum(1)))[:, None]).ravel()
        damping = 1e-5
        for i in range(steps):
            if time.monotonic() > end:
                return None, 1e9
            res = calc(v, alpha, False)
            err = np.linalg.norm(res)
            if err < (1e-10 if n >= 12 else 2e-13):
                break
            J = calc(v, alpha, True)
            G = J @ J.T
            scale = max(1e-16, np.max(np.diag(G)))
            ok = False
            for t in range(6):
                try:
                    step = J.T @ cho_solve(
                        cho_factor(G + np.eye(len(G)) * scale * damping), res
                    )
                except np.linalg.LinAlgError:
                    damping *= 10
                    continue
                trial = v - step
                en = np.linalg.norm(calc(trial, alpha, False))
                if en < err:
                    v = trial
                    damping = max(1e-14, damping * 0.2)
                    ok = True
                    break
                damping *= 8
            if not ok:
                break
        if np.linalg.norm(calc(v, alpha, False)) < 1e-7:
            for i in range(4):
                res = calc(v, alpha, False)
                J = calc(v, alpha, True)
                if np.linalg.norm(res) < 1e-13:
                    break
                trial = v - np.linalg.lstsq(J, res, rcond=1e-13)[0]
                if np.linalg.norm(calc(trial, alpha, False)) < np.linalg.norm(res):
                    v = trial
                else:
                    break
        z = v.reshape(-1, 4)
        y = z / np.sqrt(1 + (z * z).sum(1))[:, None]
        return y, np.linalg.norm(calc(v, alpha, False))

    alphas = [1.0] if S["family"] == "theoretical_weights" else np.linspace(0, 1, 6)
    for alpha in alphas:
        Y, err = fit(Y, alpha)
        print(
            "continuation",
            len(Y) * mult + center if Y is not None else "timeout",
            alpha,
            err,
            flush=True,
        )
        if Y is None or err > 1e-7:
            return
    while time.monotonic() < end:
        X = Y if free else np.vstack([Y, -Y, np.zeros((center, 4))])
        N = len(X)
        rho = np.sqrt(1 - (X * X).sum(1))
        W = atlas.VOL["hyperball"] * rho / rho.sum()
        raw = atlas.moment_residual("hyperball", n, X, W)
        if raw > 1e-13 or pdist(X).min() < 1e-5:
            return
        key = f"CA-B4-{n:02d}-{N}-PI-TW"
        rule = dict(
            id=key,
            domain="hyperball",
            dimension=4,
            family="theoretical_weights",
            degree=n,
            points=N,
            quality="PI",
            status="proposed",
            origin="found",
            author="Cubature Atlas numerical search",
            nodes=X.tolist(),
            weights=W.tolist(),
            method="Continue central source through density exponent from equal masses to normalized sqrt(1-r^2), then delete pairs with exact Gram-scaled analytic Jacobian and damped dual Newton.",
            reproduce=dict(
                script="code/hyperball_tw_fast_continue.py",
                seed=seed,
                command=f'python code/hyperball_tw_fast_continue.py --degree {n} --source {source} --seed {seed} --seconds {seconds} {"--free " if free else ""}--out results',
            ),
        )
        rule["method"] = (
            (
                "Continue unrestricted source through density exponent from source masses to normalized sqrt(1-r^2), then delete individual nodes with exact Gram-scaled analytic Jacobian and damped dual Newton."
                if free
                else rule["method"]
            )
            + " "
            + S.get("method", "")
        )
        prior = S.get("reproduce", {})
        if prior.get("command"):
            rule["reproduce"]["command"] = (
                prior["command"] + " && " + rule["reproduce"]["command"]
            )
        if prior.get("seed") is not None:
            rule["reproduce"]["seed"] = prior["seed"]
        out.mkdir(parents=True, exist_ok=True)
        write_rule(out / (key + ".json"), rule)
        print(
            "FOUND", key, raw, atlas.margin("hyperball", X), pdist(X).min(), flush=True
        )
        success = False
        for j in np.argsort(rho[: len(Y)])[:8]:
            trial, err = fit(np.delete(Y, j, axis=0), 1, 60)
            print("drop", N - mult, j, err, flush=True)
            if (
                err < 1e-10
                and trial is not None
                and pdist(trial if free else np.vstack([trial, -trial])).min() > 1e-5
            ):
                Y = trial
                success = True
                break
            if time.monotonic() > end:
                break
        if not success:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument("--free", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    search(a.degree, a.source, a.seed, a.seconds, a.out, a.free)
