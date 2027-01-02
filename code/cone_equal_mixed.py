"""Equal-weight cone rules via cyclic orbit continuation and direct invariant Newton."""

import argparse, math, shlex, sys, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from cone_eqw_gap import evaluate, project, collapsed, physical, start
from round_volume_warm import modes, verify
from rule_io import load_rule, dumps_rule


def fit(p, degree, k, seconds, ax=1):
    mode = modes(degree, "none")[1:]
    mode = mode[mode[:, 0] % k == 0]
    p = project(p.copy(), 3e-6)
    p[-ax:, :2] = 0
    stop = time.monotonic() + seconds
    ids = np.repeat(
        np.arange(len(p)), np.r_[np.full(len(p) - ax, k), np.ones(ax, dtype=int)]
    )
    col = np.array([i for i in range(3 * len(p)) if i // 3 < len(p) - ax or i % 3 == 2])

    def ev(p, want):
        r, j = evaluate(p[ids], degree, mode, want)
        if want:
            j = j.reshape(len(mode), len(ids), 3)
            J = np.zeros((len(mode), len(p), 3))
            for i, jj in enumerate(ids):
                J[:, jj, :] += j[:, i, :]
            return r, J.reshape(len(mode), -1)[:, col]
        return r, j

    R, J = ev(p, True)
    err = np.linalg.norm(R)
    lam = 0.01
    for it in range(1500):
        if time.monotonic() > stop or err < 1e-13:
            break
        H = J @ J.T
        diag = max(np.mean(np.diag(H)), 1e-12)
        for _ in range(14):
            try:
                delta = J.T @ cho_solve(cho_factor(H + lam * diag * np.eye(len(R))), R)
            except np.linalg.LinAlgError:
                lam *= 5
                continue
            d = np.zeros(p.size)
            d[col] = delta
            u = project(p - d.reshape(p.shape), 3e-6)
            T, _ = ev(u, False)
            et = np.linalg.norm(T)
            if et < err:
                p, R, err = u, T, et
                lam = max(lam * 0.3, 1e-11)
                break
            lam *= 4
        else:
            break
        R, J = ev(p, True)
    return p, err


def expand(p, k, ax):
    rr = []
    for i in range(k):
        theta = 2 * np.pi * i / k
        c, s = np.cos(theta), np.sin(theta)
        q = p[:-ax].copy()
        q[:, :2] = q[:, :2] @ np.array([[c, s], [-s, c]])
        rr.append(physical(q))
    return np.vstack(rr + [physical(p[-ax:])])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--group", type=int, default=3)
    ap.add_argument("--counts", nargs="+", type=int, required=True)
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--axis", type=int, default=4)
    ap.add_argument("--source")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    src = load_rule(a.source) if a.source else None
    mode = modes(a.degree, "none")[1:]
    evaluate(start(2, rng), a.degree, mode[:2], True)
    deadline = time.monotonic() + a.seconds
    k = a.group

    def save(p, err):
        X = expand(p, k, a.axis)
        W = np.full(len(X), math.pi / 3 / len(X))
        ok, mono, margin = verify("cone", a.degree, X, W)
        sep = cKDTree(X).query(X, k=2)[0][:, 1].min()
        if not (ok and mono < 1e-13 and sep > 1e-5 and margin > 1e-7):
            return False
        rid = f"CA-K3-{a.degree:02d}-{len(X)}-PI-EQW"
        method = "Mixed axial singleton and cyclic rotation invariant cone equal-weight Newton fit with positive physical margin, using stratified representative starts and orbit deletion. "
        chain = src["reproduce"]["command"] + " && " if src else ""
        d = dict(
            id=rid,
            family="equal_weights",
            domain="cone",
            dimension=3,
            degree=a.degree,
            points=len(X),
            quality="PI",
            origin="found",
            status="numerical",
            author="ChatGPT (AI-assisted)",
            method=method + (src["method"] if src else ""),
            reproduce=dict(
                script="code/cone_equal_mixed.py",
                seed=src["reproduce"].get("seed", a.seed) if src else a.seed,
                command=chain
                + "python code/cone_equal_mixed.py "
                + shlex.join(sys.argv[1:]),
            ),
            nodes=X.tolist(),
            weights=W.tolist(),
            residual_reported=mono,
        )
        (out / (rid + ".json")).write_text(dumps_rule(d))
        print("accepted", rid, err, mono, margin, sep, flush=True)
        return True

    best = None
    for N in a.counts:
        for trial in range(3):
            if time.monotonic() > deadline:
                break
            P = start((N - a.axis) // k + a.axis, rng)
            P[-a.axis :, :2] = 0
            P[-a.axis :, 2] = np.linspace(0.08, 0.2, a.axis)
            if src and trial == 0:
                Q = collapsed(np.array(src["nodes"]))
                idx = rng.choice(
                    len(Q), (N - a.axis) // k, replace=(N - a.axis) // k > len(Q)
                )
                P[: -a.axis] = Q[idx]
            Q, err = fit(P, a.degree, k, min(15, deadline - time.monotonic()), a.axis)
            print("fit", N, trial, err, flush=True)
            if err < 1e-11 and save(Q, err):
                best = Q
                break
        if best is not None:
            break
    while best is not None and time.monotonic() < deadline:
        found = False
        for i in rng.permutation(len(best) - a.axis)[:12]:
            if time.monotonic() > deadline:
                break
            Q, err = fit(
                np.delete(best, i, axis=0),
                a.degree,
                k,
                min(6, deadline - time.monotonic()),
                a.axis,
            )
            print(
                "delete",
                (len(best) - a.axis) * k + a.axis,
                "->",
                (len(Q) - a.axis) * k + a.axis,
                err,
                flush=True,
            )
            if err < 1e-11 and save(Q, err):
                best = Q
                found = True
                break
        if not found:
            break


if __name__ == "__main__":
    main()
