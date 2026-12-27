"""Projected damped Newton search for small PI, equal and density-weighted rules."""
import argparse
import math
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.linalg import solve_triangular, cho_factor, cho_solve
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_atlas as atlas
from rule_io import write_rule

families = dict(EQW="equal_weights", MPC="minimal_pointcount_for_degree_n_PI", TW="theoretical_weights")


def search(dom, n, tag, counts, seed, tries, out, central=False):
    rng = np.random.default_rng(seed)
    d = atlas.DIM[dom]
    vol = atlas.VOL[dom]
    free = tag == "MPC"
    sphere = dom == "sphere"
    E, target = atlas.monomials(dom, n)
    if central:
        keep = E.sum(1) % 2 == 0
        E, target = E[keep], target[keep]
    if sphere:
        keep = E[:, 2] <= 1
        E, target = E[keep], target[keep]
    target = target / vol
    # Whiten the moment system using the Gram matrix of the monomials.
    powers, moments = atlas.monomials(dom, 2*n)
    table = np.zeros((2*n+1,)*d)
    table[tuple(powers.T)] = moments / vol
    gram = table[tuple((E[:, None] + E).transpose(2, 0, 1))]
    L = np.linalg.cholesky(gram + np.eye(len(E))*1e-16)
    A = solve_triangular(L, np.eye(len(E)), lower=True)

    def project(p):
        X = p[:, :d]
        if free:
            p[:, d] = np.maximum(0.001, p[:, d])
        if dom == "cube":
            np.clip(X, -0.9999999, 0.9999999, out=X)
        elif dom == "tetra":
            np.maximum(X, 1e-7, out=X)
            X /= np.maximum(1, X.sum(1, keepdims=True)/0.9999999)
        elif dom == "prism":
            X[:, :2] = np.maximum(X[:, :2], 1e-7)
            X[:, :2] /= np.maximum(1, X[:, :2].sum(1, keepdims=True)/0.9999999)
            X[:, 2] = X[:, 2].clip(-0.9999999, 0.9999999)
        elif dom == "pyramid":
            X[:, 2] = X[:, 2].clip(0, 0.9999999)
            h = 1-X[:, 2:]
            X[:, :2] = X[:, :2].clip(-h, h)
        else:
            r = np.linalg.norm(X, axis=1, keepdims=True)
            X /= r if sphere else np.maximum(1, r)
        if central:
            pairs = len(p)//2
            X[pairs:2*pairs] = -X[:pairs]
            X[2*pairs:] = 0
            if free:
                p[pairs:2*pairs, d] = p[:pairs, d]
        return p

    def evaluate(p, jac):
        X = p[:, :d]
        w = p[:, d]/len(p) if free else np.full(len(p), 1/len(p))
        if tag == "TW" and dom == "cube":
            rho = np.prod(np.sqrt(1-X*X), axis=1)
            w = rho/rho.sum()
        elif tag == "TW" and dom == "tetra":
            t = 1-X.sum(1)
            rho = np.sqrt(X.prod(1)*t)
            w = rho/rho.sum()
        elif tag == "TW" and dom == "disk":
            rho = np.maximum(1e-15, np.linalg.norm(X, axis=1))
            w = rho/rho.sum()
        elif tag == "TW":
            x, y, z = X.T
            t = 1-x-y
            rho = np.sqrt(x*y*t*(1-z*z))
            w = rho/rho.sum()
        P = np.ones((n+1, d, len(p)))
        np.cumprod(np.broadcast_to(X.T, P[1:].shape), axis=0, out=P[1:])
        F = P[E.T, np.arange(d)[:, None]]
        M = F.prod(0)
        b = M@w
        residual = A@(b-target)
        if not jac:
            return residual, w
        J = np.empty((len(E), len(p), p.shape[1]))
        for k in range(d):
            deriv = E[:, k, None]*P[E[:, k]-1, k]
            for j in range(d):
                if j != k:
                    deriv *= F[j]
            J[:, :, k] = deriv*w
        if sphere:
            J[:, :, :d] -= (J[:, :, :d]*X).sum(2, keepdims=True)*X
        if free:
            J[:, :, d] = M/len(p)
        if tag == "TW":
            # Differentiate the normalized weights using the log-density.
            if dom == "cube":
                grad = -X/(1-X*X)
            elif dom == "tetra":
                grad = 0.5/X-0.5/t[:, None]
            elif dom == "disk":
                grad = X/rho[:, None]**2
            else:
                grad = np.stack([0.5/x-0.5/t, 0.5/y-0.5/t, -z/(1-z*z)], axis=1)
            J += ((M-b[:, None])*w)[:, :, None]*grad
        if central:
            pairs = len(p)//2
            J[:, :pairs] *= 2
            J[:, pairs:2*pairs] = 0
            J[:, 2*pairs:, :d] = 0
        return residual, A@J.reshape(len(E), -1)

    best = None
    for N in counts:
        low = math.inf
        for trial in range(tries):
            p = rng.uniform(-1, 1, (N, d+int(free)))
            if free:
                p[:, d] = 1
            if dom == "tetra":
                p[:, :3] = rng.dirichlet(np.ones(4), N)[:, :3]
            if dom == "prism":
                p[:, :2] = rng.dirichlet(np.ones(3), N)[:, :2]
            if dom == "pyramid":
                p[:, 2] = rng.beta(1, 3, N)
                p[:, :2] *= 1-p[:, 2:3]
            if best is not None and trial == 0:
                p = best[np.argsort(weights)[-N:]].copy()
            project(p)
            damping = 0.01
            for step in range(180):
                r, J = evaluate(p, True)
                err = np.linalg.norm(r)
                low = min(low, err)
                if err < 3e-15 or damping > 1e7:
                    break
                H = J@J.T
                for attempt in range(14):
                    delta = J.T@cho_solve(cho_factor(H+damping*np.eye(len(r))), r)
                    q = project(p-delta.reshape(p.shape))
                    if np.linalg.norm(evaluate(q, False)[0]) < err:
                        p = q
                        damping = max(1e-12, damping*0.25)
                        break
                    damping *= 5
            X = p[:, :d]
            w = vol*evaluate(p, False)[1]
            if atlas.moment_residual(dom, n, X, w) < 3e-14 and (N == 1 or pdist(X).min() > 1e-5):
                best = p
                weights = w
                break
        print(dom, n, tag, N, low, flush=True)
        if best is not None and (counts[0] <= counts[-1] or len(best) != N):
            break
    if best is None:
        return
    N = len(best)
    rid = f"CA-{atlas.SYM[dom]}-{n:02}-{N}-PI-{tag}"
    rule = dict(id=rid, family=families[tag], domain=dom, dimension=d, degree=n,
                points=N, quality="PI", origin="found", author="OpenAI Codex (AI-assisted)",
                status="proposed", nodes=best[:, :d].tolist(), weights=weights.tolist(),
                method="Projected damped Newton iteration on Gram-scaled moments with seeded random starts.",
                reproduce=dict(script="code/gap_search.py", seed=seed,
                               command="OPENBLAS_NUM_THREADS=1 python "+shlex.join(sys.argv)))
    folder = out/families[tag]/dom
    folder.mkdir(parents=True, exist_ok=True)
    write_rule(str(folder/(rid+".json")), rule)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["cube", "tetra", "prism", "pyramid", "ball", "sphere", "disk"])
    parser.add_argument("degree", type=int)
    parser.add_argument("tag", choices=families)
    parser.add_argument("counts", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tries", type=int, default=4)
    parser.add_argument("--central", action="store_true")
    args = parser.parse_args()
    if min(args.counts) < 1 or args.degree < 1 or args.tries < 1:
        parser.error("degree, counts and tries must be positive")
    if args.counts not in (sorted(args.counts), sorted(args.counts, reverse=True)):
        parser.error("counts must be monotone")
    if args.central and (args.domain not in ("ball", "disk", "sphere") or
                         (args.domain == "sphere" and any(k % 2 for k in args.counts))):
        parser.error("central requires ball, disk or even counts on sphere")
    if args.tag == "TW" and args.domain not in ("prism", "cube", "tetra", "disk"):
        parser.error("unsupported TW density")
    if args.central and args.tag == "TW" and any(k % 2 for k in args.counts):
        parser.error("The disk center has zero theoretical weight")
    search(args.domain, args.degree, args.tag, args.counts, args.seed, args.tries, args.out, args.central)
