"""Warm antipodal Newton fit for shell equal weights."""

import argparse, time, math, sys
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular, cho_factor, cho_solve
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
import gap_search as g
import build_atlas as a
from rule_io import load_rule, write_rule


def main(iteration_cap=220, script="code/shell_equal_polar.py"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--asymmetric", action="store_true")
    parser.add_argument("--from-rule", type=Path, required=True)
    parser.add_argument("--counts", nargs="+", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=200)
    parser.add_argument("--seed", type=int, default=182517)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    q = args.degree
    rng = np.random.default_rng(args.seed)
    rule = load_rule(args.from_rule)
    X = np.array(rule["nodes"])
    # Build exactly one representative of each antipodal pair.
    if not args.asymmetric:
        X = np.array([p for p in X if p[np.flatnonzero(abs(p) > 1e-10)[0]] > 0])
    E, target = a.monomials("shell", q)
    keep = E.sum(1) > 0
    if not args.asymmetric:
        keep &= E.sum(1) % 2 == 0
    E, target = E[keep], target[keep] / a.VOL["shell"]
    powers, moments = a.monomials("shell", 2 * q)
    table = np.zeros((2 * q + 1,) * 3)
    table[tuple(powers.T)] = moments / a.VOL["shell"]
    G = table[tuple((E[:, None] + E).transpose(2, 0, 1))] - target[:, None] * target
    A = solve_triangular(
        np.linalg.cholesky(G + np.eye(len(E)) * 1e-16), np.eye(len(E)), lower=True
    )

    def polar(x):
        r = np.linalg.norm(x, axis=1)
        return np.c_[
            np.arccos(np.clip((r - 0.75) / 0.25, -0.99999, 0.99999)),
            np.arccos(np.clip(x[:, 2] / r, -1, 1)),
            np.arctan2(x[:, 1], x[:, 0]),
        ]

    def project(p):
        p[:, 0] = np.clip(p[:, 0], 0.02, np.pi - 0.02)
        return p

    def phys(p):
        t, theta, phi = p.T
        r = 0.75 + 0.25 * np.cos(t)
        st, ct = np.sin(theta), np.cos(theta)
        sp, cp = np.sin(phi), np.cos(phi)
        s = np.c_[st * cp, st * sp, ct]
        x = s * r[:, None]
        D = np.stack(
            [
                -0.25 * np.sin(t)[:, None] * s,
                r[:, None] * np.c_[ct * cp, ct * sp, -st],
                r[:, None] * np.c_[-st * sp, st * cp, np.zeros(len(r))],
            ],
            axis=1,
        )
        return x, D

    def calc(p, jac):
        x, D = phys(p)
        w = np.full(len(p), 1 / len(p))
        M, J = g._moment_arrays(x, E, w, q, 3, jac)
        b = M @ w
        z = A @ (b - target)
        if not jac:
            return z, w
        J = np.einsum("emk,mpk->emp", J, D)
        return z, A @ J.reshape(len(E), -1)

    def fit(p, stop):
        damp = 0.005
        low = math.inf
        for it in range(iteration_cap):
            if time.monotonic() > stop:
                break
            r, J = calc(p, True)
            err = np.linalg.norm(r)
            low = min(low, err)
            if it % 40 == 0:
                print(
                    "step", len(p) * (1 if args.asymmetric else 2), it, err, flush=True
                )
            if err < 2e-13:
                break
            H = J @ J.T
            for _ in range(12):
                try:
                    d = J.T @ cho_solve(cho_factor(H + damp * np.eye(len(E))), r)
                except np.linalg.LinAlgError:
                    damp *= 5
                    continue
                t = project(p - d.reshape(p.shape))
                new = np.linalg.norm(calc(t, False)[0])
                if new < err:
                    p = t
                    damp = max(1e-13, damp * 0.3)
                    break
                damp *= 5
            if damp > 1e8:
                break
        return p, low

    def polish(p):
        from orbit_domain_proof import shell_moment

        target_exact = [shell_moment(tuple(map(int, e))) * 6 / 7 for e in E]
        ref = np.array(
            [
                np.longdouble(v.numerator) / np.longdouble(v.denominator)
                for v in target_exact
            ]
        )
        for _ in range(5):
            xp, D = phys(p)
            w = np.full(len(p), 1 / len(p))
            P = xp.astype(np.longdouble)[None, :, :] ** np.arange(q + 1)[:, None, None]
            M = P[E[:, 0], :, 0] * P[E[:, 1], :, 1] * P[E[:, 2], :, 2]
            b = M @ w.astype(np.longdouble)
            err = np.asarray(b - ref, dtype=float)
            _, J = g._moment_arrays(xp, E, w, q, 3, True)
            J = np.einsum("emk,mpk->emp", J, D)
            J = J.reshape(len(E), -1)
            scale = np.maximum(np.linalg.norm(J, axis=1), 1e-16)
            d = np.linalg.lstsq(J / scale[:, None], -err / scale, rcond=3e-15)[0]
            if np.linalg.norm(d) > 1e-3:
                break
            p = project(p + d.reshape(p.shape))
        return p

    def thin(p, m):
        xp, _ = phys(p)
        weights = np.ones(len(p))
        M, _ = g._moment_arrays(xp, E, weights, q, 3, False)
        F = A @ (M - target[:, None])
        keep = np.ones(len(p), bool)
        total = F.sum(axis=1)
        norms = (F * F).sum(axis=0)
        while keep.sum() > m:
            score = norms - 2 * total @ F + 0.02 * norms.mean() * rng.random(len(p))
            score[~keep] = np.inf
            i = int(score.argmin())
            keep[i] = False
            total -= F[:, i]
        return p[keep]

    factor = 1 if args.asymmetric else 2
    best = None
    stop = time.monotonic() + args.seconds
    for N in args.counts:
        if time.monotonic() >= stop:
            break
        if best is not None:
            p = thin(best, N // factor)
        elif N // factor >= len(X):
            other = Rotation.random(random_state=rng).apply(X)
            p = polar(
                np.vstack(
                    [
                        X,
                        other[
                            rng.choice(len(other), N // factor - len(X), replace=False)
                        ],
                    ]
                )
            )
        else:
            p = thin(polar(X), N // factor)
        p, low = fit(project(p), min(stop, time.monotonic() + 25))
        if low < 1e-7:
            p = polish(p)
        F, w = calc(p, False)
        xp, _ = phys(p)
        nodes = xp if args.asymmetric else np.vstack([xp, -xp])
        weights = np.full(N, a.VOL["shell"] / N)
        residual = a.moment_residual("shell", q, nodes, weights)
        sep = pdist(nodes).min()
        if sep < 1e-4 and low < 1e-7:
            p = project(p + rng.normal(0, 0.01, p.shape))
            p, low = fit(p, min(stop, time.monotonic() + 15))
            if low < 1e-7:
                p = polish(p)
            F, w = calc(p, False)
            xp, _ = phys(p)
            nodes = xp if args.asymmetric else np.vstack([xp, -xp])
            weights = np.full(N, a.VOL["shell"] / N)
            residual = a.moment_residual("shell", q, nodes, weights)
            sep = pdist(nodes).min()
        print("result", N, low, np.linalg.norm(F), residual, sep, flush=True)
        if residual >= 3e-13 or sep <= 1e-5 or np.linalg.norm(F) > 1e-7:
            continue
        best = p.copy()
        rid = f"CA-H3-{q:02d}-{N}-PI-EQW"
        source_reproduce = rule.get("reproduce") or {}
        source_command = source_reproduce.get("command") or ""
        rec = dict(
            id=rid,
            domain="shell",
            family="equal_weights",
            dimension=3,
            degree=q,
            points=N,
            quality="PI",
            origin="found",
            status="proposed",
            author="OpenAI Codex (AI-assisted)",
            method="Equal weights; radial cosine parametrization and reduced moment Newton fits. " + rule["method"],
            reproduce=dict(
                script=script,
                seed=source_reproduce.get("seed") if source_reproduce.get("seed") is not None else args.seed,
                command=(source_command + " && " if source_command else "") + f'python {script} --degree {q} --from-rule {args.from_rule} --counts {" ".join(map(str,args.counts))} --seconds {args.seconds} {"--asymmetric" if args.asymmetric else ""} --seed {args.seed} --out results',
            ),
            nodes=nodes.tolist(),
            weights=weights.tolist(),
        )
        args.out.mkdir(parents=True, exist_ok=True)
        write_rule(args.out / (rid + ".json"), rec)


if __name__ == "__main__":
    main()
