"""Fully symmetric pyramid rules by Levenberg-Marquardt.

Use x=(1-z)u and y=(1-z)v. The four layout digits count centre-line,
axis, diagonal and general orbits. Solve for total masses, heights,
noncentral u and general v. Signed swaps reduce each moment to the
average of two even horizontal monomials. Cholesky whitening uses their
exact product integrals. Inactive bound penalties supply zero rows.
"""

import numpy as np
from atlas_kernels import compiled
from scipy.optimize import least_squares
from scipy.linalg import solve_triangular
from pyramid_symmetric import moment
from itertools import product
import argparse
import json
from pathlib import Path

CASES = {
    6: ("3230", 0),
    7: ("3331", 3),
    8: ("3451", 4),
    9: ("3552", 29),
    10: ("5664", 26),
}


def _moment_jacobian(n, i, j, k, w, z, x, y, c, a, d, g):
    """Raw orbit monomials and all derivatives; whitening stays in BLAS."""
    N = len(w)
    powers = np.empty((n + 1, 3, N))
    powers[0] = 1.0
    for p in range(N):
        X, Y, Z = x[p] * (1 - z[p]), y[p] * (1 - z[p]), z[p]
        for q in range(1, n + 1):
            powers[q, 0, p] = X * powers[q-1, 0, p]
            powers[q, 1, p] = Y * powers[q-1, 1, p]
            powers[q, 2, p] = Z * powers[q-1, 2, p]
    A = np.empty((len(i), N))
    J = np.empty((len(i), 3*N-c+g))
    for row in range(len(i)):
        ii, jj, kk = i[row], j[row], k[row]
        for p in range(N):
            Xi, Xj = powers[ii, 0, p], powers[jj, 0, p]
            Yi, Yj = powers[ii, 1, p], powers[jj, 1, p]
            Zk = powers[kk, 2, p]
            F = 0.5 * (Xi*Yj + Xj*Yi)
            A[row, p] = F*Zk
            dx = 0.5 * (ii*powers[ii-1, 0, p]*Yj + jj*powers[jj-1, 0, p]*Yi) * Zk * w[p]
            dy = 0.5 * (ii*powers[ii-1, 1, p]*Xj + jj*powers[jj-1, 1, p]*Xi) * Zk * w[p]
            dz = kk*powers[kk-1, 2, p]*F*w[p] - dx*x[p] - dy*y[p]
            J[row, p] = A[row, p]
            J[row, N+p] = dz
            if p >= c:
                if c + a <= p < c + a + d:
                    dx += dy
                J[row, 2*N+p-c] = dx * (1-z[p])
            if p >= N-g:
                J[row, 3*N-c+p-(N-g)] = dy * (1-z[p])
    return A, J


_moment_jacobian_fast = compiled(_moment_jacobian)


def raw_moment_jacobian(n, i, j, k, w, z, x, y, c, a, d, g):
    N = len(w)
    if _moment_jacobian_fast is not None:
        A, J = _moment_jacobian_fast(n, i, j, k, w, z, x, y, c, a, d, g)
    else:
        V = np.stack([x * (1 - z), y * (1 - z), z])
        P = np.empty((n + 1, 3, N))
        P[0] = 1
        np.multiply.accumulate(np.broadcast_to(V, (n, 3, N)), axis=0, out=P[1:])
        X, Y, Z = P.transpose(1, 0, 2)
        F = 0.5 * (X[i] * Y[j] + X[j] * Y[i])
        A = F * Z[k]
        dx = (
            0.5
            * (i[:, None] * X[i - 1] * Y[j] + j[:, None] * X[j - 1] * Y[i])
            * Z[k]
            * w
        )
        dy = (
            0.5
            * (i[:, None] * Y[i - 1] * X[j] + j[:, None] * Y[j - 1] * X[i])
            * Z[k]
            * w
        )
        dz = k[:, None] * Z[k - 1] * F * w - dx * x - dy * y
        dx[:, c + a : c + a + d] += dy[:, c + a : c + a + d]
        J = np.concatenate(
            [A, dz, (dx * (1 - z))[:, c:], (dy * (1 - z))[:, N - g :]], axis=1
        )
    return A, J


def solve(n, layout, seed):
    c, a, d, g = map(int, layout)
    idx = np.array(
        [
            (i, j, k)
            for i in range(n // 2 + 1)
            for j in range(i + 1)
            for k in range(n - 2 * i - 2 * j + 1)
        ]
    )
    m = len(idx)
    q = np.array([moment(*map(int, i)) for i in idx])
    G = np.array(
        [
            [
                0.5 * (moment(*map(int, i + j)) + moment(*map(int, i + j[[1, 0, 2]])))
                for j in idx
            ]
            for i in idx
        ]
    )
    T = solve_triangular(np.linalg.cholesky(G), np.eye(m), lower=True)
    i, j, k = idx.T
    i = 2 * i
    j = 2 * j
    rng = np.random.default_rng(seed)
    N = c + a + d + g
    z = rng.beta(0.8, 2, N)
    x = rng.uniform(0.25, 0.99, N - c)
    y = rng.uniform(0.1, 0.8, g)
    w = np.r_[np.ones(c), np.full(a + d, 4.0), np.full(g, 8.0)]
    w = w * 4 / 3 / w.sum()
    u = np.r_[w, z, x, y]
    lb = np.r_[0.07 * w, np.full(N, 0.001), np.full(N - c, 0.08), np.full(g, 0.06)]
    ub = np.r_[np.full(N, 2.0), np.full(N, 0.95), np.full(N - c + g, 0.997)]
    pw = np.r_[1 / w, np.ones(len(u) - N)]

    def both(u):
        w = u[:N]
        z = u[N : 2 * N]
        x = np.zeros(N)
        x[c:] = u[2 * N : 3 * N - c]
        y = np.zeros(N)
        y[c + a : c + a + d] = x[c + a : c + a + d]
        y[N - g :] = u[3 * N - c :]
        A, J = raw_moment_jacobian(n, i, j, k, w, z, x, y, c, a, d, g)
        residual = np.concatenate([T @ (A @ w - q), pw * (u - np.clip(u, lb, ub))])
        jac = np.vstack((T @ J, np.diag(pw * ((u < lb) | (u > ub)))))
        return (residual, jac)

    state = {}

    def fun(u):
        r, state["j"] = both(u)
        return r

    res = least_squares(fun, u, jac=lambda u: state["j"], method="lm", max_nfev=220)
    if max(abs(res.fun)) > 1e-08:
        raise ValueError("No interior root")
    v = res.x
    nodes = []
    for t in range(N):
        height = v[N + t]
        radius = (1 - height) * v[2 * N + t - c] if t >= c else 0
        other = (
            0
            if t < c + a
            else radius if t < N - g else (1 - height) * v[3 * N - c + t - N + g]
        )
        orbit = sorted(
            {
                (sx * x, sy * y)
                for sx, sy in product((-1, 1), repeat=2)
                for x, y in [(radius, other), (other, radius)]
            }
        )
        nodes.extend([[x, y, height, v[t] / len(orbit)] for x, y in orbit])
    x, y, z, w = np.array(nodes).T
    if min(*w, *z, *1 - z - np.maximum(abs(x), abs(y))) <= 0:
        raise ValueError("Invalid quality")
    error = max(
        (
            abs(x**a1 * y**a2 * z**a3 @ w - value)
            for (a1, a2, a3), value in zip(idx * [2, 2, 1], q)
        )
    ) / (4 / 3)
    if error > 1e-12:
        raise ValueError("Moment error")
    script = "code/pyramid_orbits.py"
    return dict(
        id=f"CA-P3-{n:02d}-{len(nodes)}-PI-MSYM",
        family="minimal_fully_symmetric",
        domain="pyramid",
        dimension=3,
        degree=n,
        points=len(nodes),
        quality="PI",
        symmetry="full",
        origin="found",
        author="OpenAI Codex (AI-assisted)",
        method=f"C4v centre, axis, diagonal and general orbit counts {layout}. Gram-whitened invariant moments with analytic Jacobian and bound penalties.",
        reproduce=dict(
            script=script,
            seed=seed,
            command=f"OPENBLAS_NUM_THREADS=1 python {script} {n} --out results",
        ),
        residual_reported=error,
        nodes=nodes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("degree", type=int)
    parser.add_argument("--estimate", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tries", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.estimate:
        # Project the estimated count onto balanced C4v layouts.
        layers = (args.degree+1)//2
        if not 2 <= layers <= 8:
            parser.error("adaptive layouts require degrees 3 through 16")
        general = max(1, round((args.estimate-9*layers)/8))
        rule = None
        for extra in range(args.tries):
            cross = layers + (extra+1)//2
            layout = (layers, cross, cross, general+extra//2)
            for seed in range(args.seed, args.seed+3*args.tries):
                try:
                    rule = solve(args.degree, layout, seed)
                    break
                except ValueError:
                    continue
            if rule:
                break
        if not rule:
            raise SystemExit("No interior orbit fit")
        rule["reproduce"]["command"] += f" --estimate {args.estimate} --seed {args.seed} --tries {args.tries}"
    elif args.degree in CASES:
        rule = solve(args.degree, *CASES[args.degree])
    else:
        parser.error("provide --estimate for a new degree")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / (rule["id"] + ".json")).write_text(
        json.dumps(rule, indent=1) + "\n", encoding="utf8"
    )
    print(rule["id"], rule["residual_reported"])
