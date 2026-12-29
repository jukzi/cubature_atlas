"""Reduce a positive interior ball rule one point at a time."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import shlex
import time

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist, squareform
from ball_equal_free_search import System, VOLUME
from search_memory import dense_element_budget
from build_atlas import moment_residual
from rule_io import load_rule, write_rule


def evaluate(system, p):
    # Radial map and logarithmic weights keep the iterates inside and positive.
    pp = p[:, :3]
    scale = 1 / np.sqrt(1 + np.sum(pp * pp, axis=1))
    x = pp * scale[:, None]
    w = np.exp(p[:, 3])
    f, g = system.values_grad(x)
    g = (g - np.einsum("mnc,nc->mn", g, x)[:, :, None] * x[None, :, :]) * scale[None, :, None]
    residual = np.r_[w.sum() - 1, f @ w]
    jacobian = np.zeros((len(residual), len(x), 4))
    jacobian[0, :, 3] = w
    jacobian[1:, :, :3] = g * w[None, :, None]
    jacobian[1:, :, 3] = f * w
    return residual, jacobian.reshape(len(residual), -1)


def fit(system, x, w, until):
    p = np.c_[x / np.sqrt(1 - np.sum(x * x, axis=1))[:, None], np.log(w)]
    f, jac = evaluate(system, p)
    error = f @ f
    damping = 1e-4
    for _ in range(250):
        if error < 1e-25 or time.monotonic() > until:
            break
        scale = 1 / np.maximum(np.linalg.norm(jac, axis=0), .005)
        a = jac * scale
        hessian = a @ a.T
        diag = np.trace(hessian) / len(hessian)
        for _ in range(10):
            if time.monotonic() > until:
                break
            try:
                step = -scale * (a.T @ cho_solve(cho_factor(hessian + damping * diag * np.eye(len(f))), f))
            except np.linalg.LinAlgError:
                damping *= 5
                continue
            q = p + step.reshape(p.shape) * min(1., .75 / max(.75, np.max(abs(step))))
            fq, jq = evaluate(system, q)
            trial = fq @ fq
            if np.isfinite(trial) and trial < error:
                p, f, jac, error = q, fq, jq, trial
                damping = max(1e-14, damping / 4)
                break
            damping *= 5
        else:
            break
    return (p[:, :3] / np.sqrt(1 + np.sum(p[:, :3] ** 2, axis=1))[:, None],
            np.exp(p[:, 3]), math.sqrt(error))


def search(args):
    end = time.monotonic() + args.seconds
    rule = load_rule(args.source)
    if rule["domain"] != "ball" or rule["quality"] != "PI" or rule["degree"] < args.degree:
        raise ValueError("source must be a PI ball rule of at least the target degree")
    x = np.asarray(rule["nodes"])
    w = np.asarray(rule["weights"]) / VOLUME
    if np.max(np.linalg.norm(x, axis=1)) >= 1:
        raise ValueError("the radial map needs strictly interior source nodes")
    equations = math.comb(args.degree + 3, 3)
    entries = equations * max(4 * len(x), equations)
    if entries > dense_element_budget(copies=12):
        raise ValueError("dense warm search exceeds the available RAM allowance")
    system = System(args.degree)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.source.read_bytes()
    source_sha = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    chain = [len(w)]
    source_replay = rule.get("reproduce", {})
    command = shlex.join(["python", "code/ball_pi_warm_reduce.py",
                          "--degree", str(args.degree), "--source", str(args.source),
                          "--seed", str(args.seed), "--seconds", str(args.seconds),
                          "--out", str(args.out)])
    if source_replay.get("command"):
        command = source_replay["command"] + " && " + command
    seed = args.seed
    if source_replay.get("seed") is not None:
        old = source_replay["seed"]
        seed = (old if isinstance(old, list) else [old]) + [seed]
    while time.monotonic() < end and len(x) * 4 > len(system.rows) + 4:
        distances = squareform(pdist(x))
        np.fill_diagonal(distances, np.inf)
        near = distances.min(1)
        # Try light/close nodes first, then every remaining node in seed order.
        order = list(dict.fromkeys([*np.argsort(w * near)[:8],
                                    *np.argsort(w)[:8], *np.argsort(near)[:8],
                                    *rng.permutation(len(w))]))
        found = False
        for i in order:
            if time.monotonic() > end:
                break
            j = distances[i].argmin()
            xx = x.copy()
            ww = w.copy()
            xx[j] = (w[i] * x[i] + w[j] * x[j]) / (w[i] + w[j])
            ww[j] += ww[i]
            xx = np.delete(xx, i, 0)
            ww = np.delete(ww, i)
            a, b, error = fit(system, xx, ww, min(end, time.monotonic() + 12))
            print(args.degree, len(a), int(i), error, flush=True)
            if (error < 1e-12 and b.min() > 1e-8
                    and np.max(np.linalg.norm(a, axis=1)) < 1 - 1e-8
                    and pdist(a).min() > 1e-5
                    and moment_residual("ball", args.degree, a, b * VOLUME) < 1e-13):
                x, w = a, b
                found = True
                chain.append(len(w))
                rid = f"CA-B3-{args.degree:02}-{len(x)}-PI-MPC"
                method = (f"Positive interior Cartesian orthonormal moment fit with Numba analytic derivatives; "
                          f"warm deletion from {rule['id']} (source blob {source_sha}), "
                          f"accepted counts {chain}; nearest-mass centroid merge, 250 damped iterations per attempt. "
                          + rule.get("method", ""))
                result = dict(id=rid, family="minimal_pointcount_for_degree_n_PI", domain="ball",
                              dimension=3, degree=args.degree, points=len(x), quality="PI",
                              origin="found", author="OpenAI Codex (AI-assisted)", status="proposed",
                              method=method, reproduce=dict(script="code/ball_pi_warm_reduce.py",
                              seed=seed, command=command), nodes=x.tolist(), weights=(w * VOLUME).tolist())
                tmp = args.out / (rid + ".tmp")
                write_rule(tmp, result)
                tmp.replace(args.out / (rid + ".json"))
                print("ACCEPTED", rid, flush=True)
                break
        if not found:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.degree < 1 or args.seconds <= 0:
        parser.error("positive degree and seconds required")
    search(args)


if __name__ == "__main__":
    main()
