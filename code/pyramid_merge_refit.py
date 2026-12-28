"""Reduce a positive interior pyramid rule by merging and demoting its orbits.

Unlike a full null-space projection, each trial uses a local replacement, then
refits all remaining free coordinates and masses with pyramid_elim.Solver.
The optional geometric ranking is inexpensive; moment ranking estimates the
actual change to the orthogonal equations per point removed. Every accepted
rule is saved, and unsuccessful batches are halved down to a single removal.
"""
import argparse
from collections import Counter
from pathlib import Path
import shlex
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

import pyramid_elim as pe


def canonical(r):
    """Use a fixed fundamental region so nearby orbit representatives agree."""
    if r.group == "C4v":
        r.X[:, :2] = np.abs(r.X[:, :2])
        general = np.flatnonzero(np.array(r.typ) == "G")
        r.X[general, :2] = np.sort(r.X[general, :2], axis=1)[:, ::-1]
    else:
        for i, (u, v, z) in enumerate(r.X):
            while u < 0 or v < 0:
                u, v = -v, u
            r.X[i] = (u, v, z)
    return r


def candidates(r, solver, ranking):
    """Rank neighbor mergers and demotions, optionally also whole deletions."""
    physical = r.X.copy()
    physical[:, :2] *= 1 - physical[:, 2, None]
    _, neighbors = cKDTree(physical).query(physical, k=min(len(physical), 5))
    size = r.size()
    mass = size * r.w
    cand = []
    for i in range(len(physical)):
        for j in np.atleast_2d(neighbors)[i, 1:]:
            if j <= i or r.typ[i] != r.typ[j]:
                continue
            a, b = r.X[i], r.X[j]
            m, n = mass[i], mass[j]
            x = (m * a + n * b) / (m + n)
            # Weighted curvature surrogate in boundary-scaled coordinates.
            delta = (a - b) / np.sqrt(np.maximum(1e-4, np.array([
                1 - x[0]**2, 1 - x[1]**2, x[2] * (1 - x[2])
            ])))
            delta[2] *= 2
            cost = np.dot(delta, delta) * m * n / (m + n)
            cand.append((cost, i, j, "merge"))
    for i, (u, v, z) in enumerate(r.X):
        if r.typ[i] == "G" and r.group == "C4v":
            cand.append((mass[i] * (u - v)**2 / (1 - min(u, v)**2 + 1e-4), i, -1, "D"))
            cand.append((mass[i] * v * v, i, -1, "A"))
        if r.typ[i] in ("A", "D", "G"):
            cand.append((mass[i] * (u * u + v * v), i, -1, "C"))
    if ranking == "geometry":
        return sorted(cand)

    # Evaluate replacement moment changes in small blocks to bound memory.
    orig = solver.basis(r.X, False) * mass
    for i in range(len(r.w)):
        cand.append((mass[i], i, -1, "delete"))
    ranked = []
    for pos in range(0, len(cand), 128):
        block = cand[pos:pos + 128]
        new, gain, weight, old = [], [], [], []
        for _, i, j, typ in block:
            if typ == "merge":
                m, n = mass[i], mass[j]
                x = (m * r.X[i] + n * r.X[j]) / (m + n)
                w, removed = m + n, size[j]
                before = orig[:, i] + orig[:, j]
            elif typ == "delete":
                x, w, removed = r.X[i], 0, size[i]
                before = orig[:, i]
            else:
                x = pe.demote(r, i, typ).X[i]
                w, removed = mass[i], size[i] - pe.SIZE[r.group][typ]
                before = orig[:, i]
            new.append(x)
            gain.append(removed)
            weight.append(w)
            old.append(before)
        delta = solver.basis(np.array(new), False) * np.array(weight) - np.array(old).T
        cost = np.linalg.norm(delta, axis=0) / np.array(gain)
        for c, (_, i, j, typ) in zip(cost, block):
            ranked.append((float(c), i, j, typ))
    return sorted(ranked)


def replace(r, ranked, num):
    """Apply disjoint replacements; merging/demotion preserves orbit mass."""
    r = r.copy()
    size = r.size()
    used, removed = set(), set()
    numdone = 0
    for _, i, j, typ in ranked:
        if i in used or j in used:
            continue
        if typ == "merge":
            m, n = size[i] * r.w[i], size[j] * r.w[j]
            r.X[i] = (m * r.X[i] + n * r.X[j]) / (m + n)
            r.w[i] = (m + n) / size[i]
            removed.add(j)
            used.add(j)
        elif typ == "delete":
            removed.add(i)
        else:
            r = pe.demote(r, i, typ)
            r.w[i] *= size[i] / r.size()[i]
        used.add(i)
        numdone += 1
        if numdone >= num:
            break
    keep = [i for i in range(len(r.w)) if i not in removed]
    return pe.Rule(r.group, [r.typ[i] for i in keep], r.X[keep], r.w[keep])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--time", type=int, default=240)
    p.add_argument("--target", type=int, default=0, help="stop after this many points or fewer")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=516, help="deterministic method; stored for provenance")
    p.add_argument("--group", choices=("C4v", "C4"), default="C4v")
    p.add_argument("--ranking", choices=("geometry", "moment"), default="moment")
    args = p.parse_args(argv)
    start = pe.load_rule(args.source)
    if args.batch < 1 or args.time <= 0 or start["domain"] != "pyramid" or start["degree"] < args.degree:
        p.error("positive batch/time and pyramid source of at least the requested degree required")
    now = time.monotonic()
    r = canonical(pe.from_nodes([list(x) + [w] for x, w in zip(start["nodes"], start["weights"])], args.group))
    solver = pe.Solver(args.degree, args.group, 1e-8)
    print("BASE", r.points(), Counter(r.typ), len(r.layout()), solver.M,
          np.max(np.abs(solver.residual(r))), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    opts = SimpleNamespace(degree=args.degree, group=args.group, seed=args.seed)
    command = "OPENBLAS_NUM_THREADS=1 python code/pyramid_merge_refit.py " + shlex.join(
        argv if argv is not None else sys.argv[1:])
    previous = start.get("reproduce", {})
    seeds = previous.get("seed")
    seeds = (seeds if isinstance(seeds, list) else [seeds]) if seeds is not None else []
    command_chain = " && ".join(c for c in (previous.get("command"), command) if c)
    batch = args.batch
    while r.points() > args.target and time.monotonic() - now < args.time:
        ranked = candidates(r, solver, args.ranking)
        if not ranked:
            break
        trial = replace(r, ranked, batch)
        if trial.points() >= r.points():
            break
        print("TRY", batch, r.points(), trial.points(), np.max(np.abs(solver.residual(trial))), flush=True)
        trial, residual = solver.solve(trial, 25, tol=5e-14, stall=10)
        print("SOLVE", trial.points(), residual, "time", time.monotonic() - now, flush=True)
        if residual < 2e-13:
            physical = np.array(trial.nodes())[:, :3]
            gap = cKDTree(physical).query(physical, k=2)[0][:, 1].min()
            print("GAP", gap, flush=True)
            if gap > 1e-5:
                rule = pe.make_rule(trial, opts, command, start)
                rule.update(id=f"CA-P3-{args.degree:02d}-{trial.points()}-PI-MPC",
                            family="minimal_pointcount_for_degree_n_PI", author="OpenAI (AI-assisted)",
                            method=f"Mass-preserving nearest-neighbor orbit merging, {args.group} orbit "
                                   f"demotion and optional deletion ranked by {args.ranking}; analytic "
                                   f"orthogonal-basis damped Gauss–Newton refit from {start['id']}. "
                                   f"{start.get('method', '')}",
                            reproduce=dict(script="code/pyramid_merge_refit.py", seed=seeds + [args.seed],
                                           command=command_chain))
                for key in ("source", "reference"):
                    if key in start:
                        rule[key] = start[key]
                pe.write_rule(str(args.out / (rule["id"] + ".json")), rule)
                r = canonical(trial)
                print("ACCEPT", r.points(), Counter(r.typ), flush=True)
                batch = min(args.batch, batch * 2)
                continue
        if batch <= 1:
            break
        batch = max(1, batch // 2)


if __name__ == "__main__":
    main()
