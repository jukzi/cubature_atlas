"""Cylinder theoretical-weight search in a stable orthonormal basis."""

import argparse, time, sys, shlex
from pathlib import Path
import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist, squareform
from scipy.stats import qmc
from round_volume_warm import modes, shape, compress
from rule_io import load_rule, write_rule
import build_atlas as a


@njit(cache=True)
def eval_basis(P, mode, n):
    V = np.empty((len(mode), len(P)))
    G = np.empty((len(mode), len(P), 3))
    for i in range(len(P)):
        x, y, z = P[i]
        t = 2 * (x * x + y * y) - 1
        L = np.empty(n + 1)
        dL = np.empty(n + 1)
        L[0] = 1.0
        dL[0] = 0.0
        L[1] = z
        dL[1] = 1.0
        for k in range(2, n + 1):
            L[k] = ((2 * k - 1) * z * L[k - 1] - (k - 1) * L[k - 2]) / k
            dL[k] = ((2 * k - 1) * (L[k - 1] + z * dL[k - 1]) - (k - 1) * dL[k - 2]) / k
        A = np.empty(n + 1, np.complex128)
        A[0] = 1.0 + 0j
        for m in range(1, n + 1):
            A[m] = A[m - 1] * (x + 1j * y)
        J = np.zeros((n + 1, n // 2 + 1))
        dJ = np.zeros_like(J)
        for m in range(n + 1):
            J[m, 0] = 1.0
            if m + 2 <= n:
                J[m, 1] = 0.5 * (-m + (m + 2) * t)
                dJ[m, 1] = 0.5 * (m + 2)
            for j in range(2, (n - m) // 2 + 1):
                aa = 2 * j + m
                c = (aa - 1) * (aa * (aa - 2) * t - m * m)
                dc = (aa - 1) * aa * (aa - 2)
                b = 2 * (j - 1) * (j + m - 1) * aa
                den = 2 * j * (j + m) * (aa - 2)
                J[m, j] = (c * J[m, j - 1] - b * J[m, j - 2]) / den
                dJ[m, j] = (
                    dc * J[m, j - 1] + c * dJ[m, j - 1] - b * dJ[m, j - 2]
                ) / den
        for krow in range(len(mode)):
            m, j, k, d, s = mode[krow]
            p = A[m]
            pp = m * A[max(0, m - 1)]
            ar = p.imag if s else p.real
            ax = pp.imag if s else pp.real
            ay = pp.real if s else -pp.imag
            norm = np.sqrt((d + 1) * (2 * k + 1) * (2 if m else 1))
            R = ar * J[m, j]
            V[krow, i] = norm * R * L[k]
            G[krow, i, 0] = norm * L[k] * (ax * J[m, j] + 4 * x * ar * dJ[m, j])
            G[krow, i, 1] = norm * L[k] * (ay * J[m, j] + 4 * y * ar * dJ[m, j])
            G[krow, i, 2] = norm * R * dL[k]
    return V, G


def mapped(U):
    Q = U[:, :2]
    s = 1 / np.sqrt(1 + (Q * Q).sum(1))
    X = Q * s[:, None]
    z = np.tanh(U[:, 2])
    return np.c_[X, z], s, 1 - z * z


def inverse(P):
    return np.c_[
        P[:, :2] / np.sqrt(1 - (P[:, :2] ** 2).sum(1))[:, None], np.arctanh(P[:, 2])
    ]


def fit(P, n, sym, end, maxit=450, homotopy=False):
    mode = modes(n, sym)[1:]
    U = inverse(P)

    def calc(U):
        X, s, h = mapped(U)
        V, G = eval_basis(X, mode, n)
        rho = s * np.sqrt(h)
        W = rho / rho.sum()
        R = V @ W
        G[:, :, :2] = (
            G[:, :, :2]
            - np.einsum("mnc,nc->mn", G[:, :, :2], X[:, :2])[:, :, None]
            * X[None, :, :2]
        ) * s[None, :, None]
        G[:, :, 2] *= h[None, :]
        log = np.c_[-X[:, :2] * s[:, None], -X[:, 2]]
        J = (G + (V - R[:, None])[:, :, None] * log[None, :, :]) * W[None, :, None]
        return R, J.reshape(len(R), -1)

    target = calc(U)[0] if homotopy else np.zeros(len(mode))
    t = 0.0
    step = 0.5 if homotopy else 1.0
    best = float("inf")
    while t < 1 and time.monotonic() < end:
        nxt = min(1.0, t + step)
        Z = U.copy()
        goal = (1 - nxt) * target
        lam = 1e-5
        best = float("inf")
        for it in range(maxit):
            if time.monotonic() > end:
                break
            R, J = calc(Z)
            R -= goal
            e = np.linalg.norm(R)
            best = min(e, best)
            if e < 3e-13:
                break
            H = J @ J.T
            di = np.diag_indices_from(H)
            for _ in range(8):
                A = H.copy()
                A[di] += lam
                d = J.T @ cho_solve(
                    cho_factor(A, check_finite=False), R, check_finite=False
                )
                for alpha in (1.0, 0.5, 0.25):
                    ZZ = np.clip(Z - alpha * d.reshape(Z.shape), -100.0, 100.0)
                    ZZ[:, 2] = ZZ[:, 2].clip(-5.0, 5.0)
                    w = np.linalg.norm(calc(ZZ)[0] - goal)
                    if w < e:
                        break
                if w < e:
                    Z = ZZ
                    lam = max(1e-12, lam / 3)
                    break
                lam *= 5
            if lam > 1e8:
                break
        print(
            "stage", n, len(P) * (2 if sym == "central" else 1), nxt, best, flush=True
        )
        if best < 3e-13:
            U = Z
            t = nxt
            step = min(1.0, 1.5 * step)
        else:
            if not homotopy:
                return None, best
            step /= 2
            if step < 0.03:
                return None, best
    if t < 1:
        return None, best
    return mapped(U)[0], best


def resize(P, N, sym, seed):
    pool = qmc.Halton(3, scramble=True, seed=seed).random(2500)
    # Low-discrepancy additions distributed throughout physical cylinder.
    r = np.sqrt(pool[:, 0]) * 0.999
    pool = np.c_[
        r * np.cos(2 * np.pi * pool[:, 1]),
        r * np.sin(2 * np.pi * pool[:, 1]),
        1.998 * pool[:, 2] - 0.999,
    ]
    while len(P) < N:
        D = np.linalg.norm(pool[:, None, :] - P[None, :, :], axis=2).min(1)
        if sym == "central":
            D = np.minimum(
                D, np.linalg.norm(pool[:, None, :] + P[None, :, :], axis=2).min(1)
            )
        i = np.argmax(D)
        P = np.vstack((P, pool[i]))
    return P


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--seconds", type=int, default=200)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--free", action="store_true")
    o = p.parse_args()
    o.out.mkdir(exist_ok=True, parents=True)
    src = load_rule(o.source)
    sym = "none" if o.free else "central"
    k = 1 if o.free else 2
    P, _, K = compress(src, sym)
    if sym == "central":
        P = P[K == 2]
    # Check optimized basis and analytic Jacobian against source implementation.
    mode = modes(o.degree, sym)
    V, G = eval_basis(P[:4], mode, o.degree)
    VV, GG = shape("cylinder", mode, P[:4, :2], P[:4, 2], True)
    assert np.max(abs(V - VV)) < 1e-11 and np.max(abs(G - GG)) < 1e-10
    end = time.monotonic() + o.seconds
    q = o.degree

    def save(P):
        X = np.vstack((P, -P)) if k == 2 else P
        rho = np.sqrt((1 - (X[:, :2] ** 2).sum(1)) * (1 - X[:, 2] ** 2))
        W = rho * a.VOL["cylinder"] / rho.sum()
        resid = a.moment_residual("cylinder", q, X, W)
        dev = a.theoretical_weight_deviation("cylinder", X, W)
        margin = a.margin("cylinder", X)
        sep = pdist(X).min()
        if resid > a.RES_TOL or dev > a.THEO_WEIGHT_TOL or margin <= 1e-7 or sep < 1e-5:
            return False
        N = len(X)
        rid = f"CA-Y3-{q:02d}-{N}-PI-TW"
        old = src["reproduce"]
        rr = dict(
            id=rid,
            family="theoretical_weights",
            domain="cylinder",
            dimension=3,
            degree=q,
            points=N,
            quality="PI",
            origin="found",
            author="ChatGPT (AI-assisted)",
            status="proposed",
            nodes=X.tolist(),
            weights=W.tolist(),
            method="Normalized boundary density in stable Cartesian Zernike-Legendre basis, mapped Newton with degree and moment homotopy. "
            + src["method"],
            reproduce=dict(
                script="code/cylinder_tw_orthogonal.py",
                seed=old.get("seed") if old.get("seed") is not None else o.seed,
                command=old["command"]
                + " && python code/cylinder_tw_orthogonal.py "
                + shlex.join(sys.argv[1:]),
            ),
        )
        write_rule(o.out / (rid + ".json"), rr)
        print("ACCEPT", rid, resid, dev, margin, sep, flush=True)
        return True

    P = resize(P, o.start // k, sym, o.seed)
    for degree in sorted(set([min(q, src["degree"]), q])):
        Y, er = fit(P, degree, sym, min(end, time.monotonic() + 70), homotopy=True)
        if Y is None:
            return
        P = Y
    if not save(P):
        return
    while time.monotonic() < end:
        D = squareform(pdist(P))
        np.fill_diagonal(D, np.inf)
        if k == 2:
            ds = np.linalg.norm(P[:, None, :] + P[None, :, :], axis=2)
            np.fill_diagonal(ds, np.inf)
            D = np.minimum(D, ds)
        ranking = np.argsort(
            np.sqrt((1 - (P[:, :2] ** 2).sum(1)) * (1 - P[:, 2] ** 2)) * D.min(1)
        )
        ok = False
        for i in ranking[:6]:
            if time.monotonic() >= end:
                break
            XX, er = fit(np.delete(P, i, 0), q, sym, min(end, time.monotonic() + 12))
            if XX is not None and save(XX):
                P = XX
                ok = True
                break
        if not ok:
            break


if __name__ == "__main__":
    main()
