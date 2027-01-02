"""Warm antipodal Newton fit for new shell theoretical weights."""

import argparse, time, math, sys
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular, cho_factor, cho_solve
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
import gap_search as g
import build_atlas as a
from rule_io import load_rule, write_rule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asymmetric", action="store_true")
    parser.add_argument("--degree", type=int, required=True)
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
    factor = 1 if args.asymmetric else 2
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
        p[:, 0] = np.clip(p[:, 0], 0.001, np.pi - 0.001)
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
        den = np.sin(p[:, 0])
        w = den / den.sum()
        M, J = g._moment_arrays(x, E, w, q, 3, jac)
        b = M @ w
        z = A @ (b - target)
        if not jac:
            return z, w
        J = np.einsum("emk,mpk->emp", J, D)
        J[:, :, 0] += (M - b[:, None]) * w / np.tan(p[:, 0])
        return z, A @ J.reshape(len(E), -1)

    def fit(p, stop):
        damp = 0.005
        low = math.inf
        for it in range(800):
            if time.monotonic() > stop:
                break
            r, J = calc(p, True)
            err = np.linalg.norm(r)
            low = min(low, err)
            if it % 40 == 0:
                print("step", len(p) * factor, it, err, flush=True)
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
            den = np.sin(p[:, 0])
            w = den / den.sum()
            P = xp.astype(np.longdouble)[None, :, :] ** np.arange(q + 1)[:, None, None]
            M = P[E[:, 0], :, 0] * P[E[:, 1], :, 1] * P[E[:, 2], :, 2]
            b = M @ w.astype(np.longdouble)
            err = np.asarray(b - ref, dtype=float)
            _, J = g._moment_arrays(xp, E, w, q, 3, True)
            J = np.einsum("emk,mpk->emp", J, D)
            J[:, :, 0] += (
                (np.asarray(M - b[:, None], dtype=float)) * w / np.tan(p[:, 0])
            )
            J = J.reshape(len(E), -1)
            scale = np.maximum(np.linalg.norm(J, axis=1), 1e-16)
            d = np.linalg.lstsq(J / scale[:, None], -err / scale, rcond=1e-10)[0]
            if np.linalg.norm(d) > 1e-3:
                break
            p = project(p + d.reshape(p.shape))
        return p

    best = None
    stop = time.monotonic() + args.seconds
    for N in args.counts:
        if time.monotonic() >= stop:
            break
        if best is not None:
            inds = np.argsort(np.sin(best[:, 0]))
            p = np.delete(best, inds[0 : len(best) - N // factor], axis=0)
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
            p = polar(X)
            inds = np.argsort(np.sin(p[:, 0]))
            p = np.delete(p, inds[: len(p) - N // factor], axis=0)
        p, low = fit(project(p), min(stop, time.monotonic() + 90))
        if low < 1e-7:
            before = p.copy()
            p = polish(p)

            def metric(s):
                x, _ = phys(s)
                w = np.sin(s[:, 0])
                if not args.asymmetric:
                    x = np.vstack([x, -x])
                    w = np.tile(w, 2)
                w *= a.VOL["shell"] / w.sum()
                return a.moment_residual("shell", q, x, w)

            # Guard the raw-moment refinement against ill-conditioning.
            if metric(p) > metric(before):
                p = before
        F, w = calc(p, False)
        xp, _ = phys(p)
        nodes = xp if args.asymmetric else np.vstack([xp, -xp])
        r = np.linalg.norm(nodes, axis=1)
        weights = np.sqrt((1 - r) * (r - 0.5))
        weights *= a.VOL["shell"] / weights.sum()
        residual = a.moment_residual("shell", q, nodes, weights)
        sep = pdist(nodes).min()
        print("result", N, low, np.linalg.norm(F), residual, sep, flush=True)
        if residual >= a.RES_TOL / 10 or sep <= 1e-5 or np.linalg.norm(F) > 1e-7:
            if best is not None:
                break
            continue
        best = p.copy()
        rid = f"CA-H3-{q}-{N}-PI-TW"
        rec = dict(
            id=rid,
            domain="shell",
            family="theoretical_weights",
            dimension=3,
            degree=q,
            points=N,
            quality="PI",
            origin="found",
            status="proposed",
            author="OpenAI Codex (AI-assisted)",
            method="New shell density radial-angle continuation and moment Newton fits; "
            + rule["method"],
            reproduce=dict(
                script="code/shell_density_extended.py",
                seed=(
                    rule["reproduce"].get("seed")
                    if rule["reproduce"].get("seed") is not None
                    else args.seed
                ),
                command=rule["reproduce"]["command"]
                + f" && python code/shell_density_extended.py --degree {q} --from-rule {args.from_rule} --counts {' '.join(map(str,args.counts))} --seconds {args.seconds} --seed {args.seed} {'--asymmetric' if args.asymmetric else ''} --out results",
            ),
            nodes=nodes.tolist(),
            weights=weights.tolist(),
        )
        args.out.mkdir(parents=True, exist_ok=True)
        write_rule(args.out / (rid + ".json"), rec)


if __name__ == "__main__":
    main()
