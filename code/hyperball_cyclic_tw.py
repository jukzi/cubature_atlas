"""Fit prescribed sqrt(1-r^2) weights in cyclic complex-plane orbits."""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from hyperball_cyclic_equal import basis, polys
from rule_io import write_rule
import build_atlas as atlas


def search(a):
    e, im, tar, A = basis(a.degree, a.group, a.frequency)
    print("equations", len(A), flush=True)
    rng = np.random.default_rng(a.seed)
    end = time.monotonic() + a.seconds

    def fun(z, jac=False):
        z = z.reshape(-1, 4)
        R = np.sqrt(1 + (z * z).sum(1))
        x = z / R[:, None]
        rho = 1 / R
        w = rho / rho.sum()
        v, j = polys(x, e, im)
        b = v @ w
        r = A @ (b - tar)
        if not jac:
            return r
        J = (j - (j * x[None]).sum(2, keepdims=True) * x[None]) / R[None, :, None]
        J *= w[None, :, None]
        J -= ((v - b[:, None]) * w[None])[:, :, None] * (z / R[:, None] ** 2)[None]
        return r, A @ J.reshape(len(e), -1)

    def fit(x, steps=160):
        z = (x / np.sqrt(1 - (x * x).sum(1))[:, None]).ravel()
        d = 1e-4
        for k in range(steps):
            if time.monotonic() > end:
                break
            r, J = fun(z, True)
            err = np.linalg.norm(r)
            if err < 1e-12:
                break
            G = J @ J.T
            s = np.diag(G).max()
            for h in range(8):
                dz = J.T @ cho_solve(cho_factor(G + np.eye(len(G)) * s * d), r)
                u = z - dz
                if np.linalg.norm(fun(u)) < err:
                    z = u
                    d = max(1e-14, d * 0.25)
                    break
                d *= 8
            else:
                break
        x = z.reshape(-1, 4)
        x = x / np.sqrt(1 + (x * x).sum(1))[:, None]
        return x, np.linalg.norm(fun(z))

    def save(x):
        ang = 2 * np.pi * np.arange(a.group) / a.group
        z = ((x[:, 0] + 1j * x[:, 1])[:, None] * np.exp(1j * ang)).ravel()
        w = ((x[:, 2] + 1j * x[:, 3])[:, None] * np.exp(1j * a.frequency * ang)).ravel()
        X = np.c_[z.real, z.imag, w.real, w.imag]
        rho = np.sqrt(1 - (X * X).sum(1))
        W = rho / rho.sum() * atlas.VOL["hyperball"]
        raw = atlas.moment_residual("hyperball", a.degree, X, W)
        if raw > 1e-13 or pdist(X).min() < 1e-6:
            return False
        N = len(X)
        key = f"CA-B4-{a.degree:02d}-{N}-PI-TW"
        script = "code/hyperball_cyclic_tw.py"
        rec = dict(
            id=key,
            domain="hyperball",
            family="theoretical_weights",
            dimension=4,
            degree=a.degree,
            points=N,
            quality="PI",
            origin="found",
            status="proposed",
            method="Cyclic complex-plane rotation orbits with prescribed normalized sqrt(1-r^2) masses and analytic Jacobian of Gram-whitened invariant moments. Remove whole orbits.",
            reproduce=dict(
                script=script,
                seed=a.seed,
                command=f"python {script} --degree {a.degree} --group {a.group} --frequency {a.frequency} --orbits {a.orbits} --min-orbits {a.min_orbits} --seed {a.seed} --seconds {a.seconds} --out results",
            ),
            nodes=X.tolist(),
            weights=W.tolist(),
        )
        write_rule(a.out / (key + ".json"), rec)
        print(
            "FOUND", key, raw, atlas.margin("hyperball", X), pdist(X).min(), flush=True
        )
        return True

    prev = None
    for m in range(a.orbits, a.min_orbits - 1, -1):
        for tr in range(8):
            if time.monotonic() > end:
                return
            if prev is None:
                x = rng.normal(size=(m, 4))
                r = ((rng.permutation(m) + rng.random(m)) / m) ** 0.25
                x *= r[:, None] / np.linalg.norm(x, axis=1)[:, None]
            else:
                x = np.delete(prev, np.argsort(1 - (prev * prev).sum(1))[tr], axis=0)
            x, err = fit(x)
            print(m, tr, err, flush=True)
            if err < 1e-10 and save(x):
                prev = x
                break
        else:
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k, v in [
        ("degree", 13),
        ("group", 12),
        ("frequency", 5),
        ("orbits", 49),
        ("min-orbits", 44),
        ("seed", 20252026),
        ("seconds", 180),
    ]:
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    search(a)
