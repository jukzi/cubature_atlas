"""Extend a central-symmetric cylinder rule to a higher degree by continuation."""
import argparse
import os
import shlex
import sys
import time
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.optimize import least_squares

from round_volume_warm import PolarSystem, compress, expand, verify
from rule_io import load_rule, dumps_rule


class Budget(Exception):
    """Stop the fit when its allocated time expires."""


def split_pairs(nodes, masses, point_count, seed):
    """Split heavy interior pairs while preserving mass and central inversion."""
    nodes = list(nodes)
    masses = list(masses)
    rng = np.random.default_rng(seed)
    while 2 * len(masses) < point_count:
        for i in np.argsort(masses)[::-1]:
            x = nodes[i]
            margin = min(1 - np.linalg.norm(x[:2]), 1 - abs(x[2]))
            if margin > 1e-5:
                break
        else:
            raise ValueError("no interior split point")
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        delta = min(.06, .3 * margin)
        nodes[i] = x + delta * v
        nodes.append(x - delta * v)
        masses[i] *= .5
        masses.append(masses[i])
    return np.asarray(nodes), np.asarray(masses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--points", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=150)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    src = load_rule(args.source)
    if (
        src["domain"] != "cylinder"
        or args.degree <= src["degree"]
        or args.points <= src["points"]
        or args.points % 2
        or args.seconds <= 0
    ):
        parser.error("central cylinder extension needs a higher degree and larger even node count")
    nodes, masses, sizes = compress(src, "central")
    if not np.all(sizes == 2):
        parser.error("source must contain only central pairs")
    nodes, masses = split_pairs(nodes, masses, args.points, args.seed)
    sizes = np.full(len(masses), 2)
    system = PolarSystem(args.degree, nodes, masses, sizes, "central", 1e-7)
    params = system.p[system.mask].copy()
    desired = system.target.copy()
    initial = system.evaluate(params, False)[0] + desired
    deadline = time.monotonic() + args.seconds
    t = 0.
    step = .25
    print(
        "start", len(masses) * 2, "invariant equations", len(desired),
        "target norm", np.linalg.norm(initial - desired), flush=True,
    )

    def fun(p):
        if time.monotonic() > deadline:
            raise Budget
        return system.evaluate(p, False)[0]

    while t < 1 and time.monotonic() < deadline:
        nxt = min(1., t + step)
        system.target = (1 - nxt) * initial + nxt * desired
        try:
            fit = least_squares(
                fun, params, jac=lambda z: system.evaluate(z, True)[1],
                bounds=(system.lo, system.hi), x_scale="jac",
                gtol=1e-15, ftol=1e-15, xtol=1e-15, max_nfev=300,
            )
        except Budget:
            break
        norm = np.linalg.norm(fit.fun)
        print("stage", nxt, "norm", norm, "iterations", fit.nfev, flush=True)
        if norm < (3e-13 if nxt == 1 else 1e-8):
            params = fit.x
            t = nxt
            step = min(.35, step * 1.5)
        else:
            step *= .5
            if step < .0078125:
                break
    if t < 1:
        print("no solution, reached", t, flush=True)
        return
    nodes, masses = system.expanded(params)
    full, weights = expand("cylinder", nodes, masses, sizes, "central")
    ok, mono, margin = verify("cylinder", args.degree, full, weights)
    if not ok:
        print("rejected", mono, margin, flush=True)
        return
    rid = f"CA-Y3-{args.degree:02d}-{len(weights)}-PI-MPC"
    prev = src.get("reproduce", {})
    command = "python code/cylinder_degree_extend.py " + shlex.join(sys.argv[1:])
    if prev.get("command"):
        command = prev["command"] + " && " + command
    seed = prev.get("seed")
    if seed is None:
        seed = args.seed
    rule = dict(
        id=rid, family="minimal_pointcount_for_degree_n_PI", domain="cylinder",
        dimension=3, degree=args.degree, points=len(weights), quality="PI",
        origin="found",
        method=(
            f"Central-inversion degree continuation with mass-preserving split pairs from {src['id']}, "
            "full invariant Cartesian Zernike-Legendre moments and reflective polar trust region. "
            + src.get("method", "")
        ),
        author="ChatGPT (AI-assisted)", status="numerical",
        reproduce=dict(script="code/cylinder_degree_extend.py", seed=seed, command=command),
        nodes=full.tolist(), weights=weights.tolist(), residual_reported=mono,
    )
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    (out / (rid + ".json")).write_text(dumps_rule(rule), encoding="utf-8")
    print("accepted", rid, norm, mono, margin, min(weights), flush=True)


if __name__ == "__main__":
    main()
