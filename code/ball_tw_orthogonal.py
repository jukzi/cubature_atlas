"""Theoretical-weight ball cubature, normalized hemisphere density in stable orthogonal Cartesian basis."""

import argparse, time, sys, math
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
import ball_equal_free_search as b
import build_atlas as a
from rule_io import load_rule, write_rule


class TW(b.System):
    def eval(self, p):
        s = 1 / np.sqrt(1 + np.sum(p * p, axis=1))
        X = p * s[:, None]
        F, grad = self.values_grad(X)
        w = s / s.sum()
        r = F @ w
        grad = (
            grad - np.einsum("mnc,nc->mn", grad, X)[:, :, None] * X[None, :, :]
        ) * s[None, :, None]
        J = (
            grad - (F - r[:, None])[:, :, None] * X[None, :, :] * s[None, :, None]
        ) * w[None, :, None]
        return r, J.reshape(len(F), -1)


def unique_pairs(X):
    out = []
    used = set()
    for i, x in enumerate(X):
        if i in used or np.linalg.norm(x) < 1e-10:
            continue
        j = np.argmin(np.linalg.norm(X + x, axis=1))
        used |= {i, j}
        out.append(x)
    return np.array(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--seconds", type=int, default=80)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--free-warm", action="store_true")
    p.add_argument(
        "--direct-resize",
        action="store_true",
        help="Resize free warm source to the requested point count before fitting",
    )
    z = p.parse_args()
    rng = np.random.default_rng(z.seed)
    stop = time.monotonic() + z.seconds
    z.out.mkdir(parents=True, exist_ok=True)
    src = load_rule(z.source)
    X = np.asarray(src["nodes"])
    central = not z.free_warm
    sys = TW(z.degree, central)
    best = None

    def save(X):
        if central:
            X = np.vstack([X, -X])
        rho = np.sqrt(np.maximum(0, 1 - np.sum(X * X, axis=1)))
        W = a.VOL["ball"] * rho / rho.sum()
        err = a.moment_residual("ball", z.degree, X, W)
        dev = a.theoretical_weight_deviation("ball", X, W)
        if (
            err > 3e-14
            or dev > 1e-13
            or min(W) <= 0
            or a.margin("ball", X) <= 0
            or pdist(X).min() < 1e-5
        ):
            return False
        N = len(W)
        rid = f"CA-B3-{z.degree:02d}-{N}-PI-TW"
        cmd = (
            f"python code/ball_tw_orthogonal.py --degree {z.degree} --start {z.start} --seed {z.seed} --seconds {z.seconds} --source {z.source} --out results"
            + (" --free-warm" if z.free_warm else "")
            + (" --direct-resize" if z.direct_resize else "")
        )
        print(
            "SAVE",
            rid,
            err,
            dev,
            "minsep",
            pdist(X).min(),
            "margin",
            a.margin("ball", X),
            flush=True,
        )
        write_rule(
            z.out / (rid + ".json"),
            dict(
                id=rid,
                family="theoretical_weights",
                domain="ball",
                degree=z.degree,
                dimension=3,
                points=N,
                quality="PI",
                origin="found",
                status="proposed",
                author="Cubature Atlas numerical search",
                nodes=X.tolist(),
                weights=W.tolist(),
                method="Normalized sqrt(1-r^2) density via stable Cartesian orthogonal basis, mapped Gauss-Newton, warm deletion; starting from: "
                + src["method"],
                reproduce=dict(
                    script="code/ball_tw_orthogonal.py",
                    seed=(
                        src["reproduce"].get("seed")
                        if src["reproduce"].get("seed") is not None
                        else z.seed
                    ),
                    command=src["reproduce"]["command"] + " && " + cmd,
                ),
            ),
        )
        return True

    if central:
        X = unique_pairs(X)
    for i in range(10):
        N = (z.start // 2 if central else z.start) + i
        if time.monotonic() > stop:
            break
        if z.free_warm and i == 0 and not z.direct_resize:
            xx = X
        else:
            xx = b.warm_resize(X, N, int(rng.integers(1 << 30)))
        y, r = b.fit(
            sys,
            xx,
            min(stop, time.monotonic() + (30 if z.direct_resize else 12)),
            iters=400,
        )
        print("fit", N * (2 if central else 1), r, flush=True)
        if r < 1e-10 and save(y):
            best = y
            break
    if best is None:
        return
    while time.monotonic() < stop:
        found = False
        order = np.argsort(np.linalg.norm(best, axis=1))[::-1]
        for i in order[: min(14, len(best))]:
            if time.monotonic() > stop:
                break
            y, r = b.fit(
                sys, np.delete(best, i, 0), min(stop, time.monotonic() + 7), iters=220
            )
            print("try", (len(best) - 1) * (2 if central else 1), r, flush=True)
            if r < 1e-10 and save(y):
                best = y
                found = True
                break
        if not found:
            break


if __name__ == "__main__":
    main()
