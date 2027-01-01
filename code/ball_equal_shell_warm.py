"""Warm full-symmetric ball equal-weight shell thinning from higher degree."""
import argparse
from pathlib import Path
import shlex
import time

import numpy as np
from scipy.spatial import cKDTree

import ball_harmonic_search as bh
import ball_symmetric_search as bs
from ball_equal_orbit_search import fit
from rule_io import load_rule, write_rule


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--upper", type=Path, required=True)
    p.add_argument("--min-n", type=int, required=True)
    p.add_argument("--max-n", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--seconds", type=int, default=80)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.degree < 3 or not 1 <= a.min_n <= a.max_n or a.seconds <= 0:
        p.error("degree >= 3, valid node counts and positive budget required")
    source = load_rule(a.upper)
    if source.get("domain") != "ball" or source.get("degree", 0) < a.degree:
        p.error("source must be a ball rule of sufficient degree")
    x = np.asarray(source["nodes"])
    weights = np.asarray(source["weights"])
    if not np.all(weights == weights[0]) or bh.atlas.rule_symmetry_key(source) != "full":
        p.error("source must be fully symmetric with equal weights")
    orig = bs.orbits_of(x, weights)
    rng = np.random.default_rng(a.seed)
    end = time.monotonic() + a.seconds
    cap = a.max_n
    system = bh.HarmonicSystem(a.degree)
    a.out.mkdir(parents=True, exist_ok=True)
    command = source["reproduce"]["command"] + " && " + shlex.join([
        "python", "code/ball_equal_shell_warm.py", "--degree", str(a.degree), "--upper",
        str(a.upper), "--min-n", str(a.min_n), "--max-n", str(a.max_n), "--seed",
        str(a.seed), "--seconds", str(a.seconds), "--out", "results",
    ])
    old_seed = source["reproduce"].get("seed")
    seeds = old_seed if isinstance(old_seed, list) else ([] if old_seed is None else [old_seed])
    seeds = [*seeds, a.seed]
    best = np.inf

    def save(output):
        nonlocal cap
        x, weights = bh.validated(a.degree, output)
        count = len(x)
        sep = cKDTree(x).query(x, k=2)[0][:, 1].min()
        if sep < .003 or bh.atlas.margin("ball", x) < 1e-5:
            return False
        name = f"CA-B3-{a.degree:02d}-{count}-PI-EQW"
        rec = dict(
            id=name, domain="ball", degree=a.degree, dimension=3, points=count,
            family="equal_weights", quality="PI", symmetry="full", status="proposed",
            origin="found", author="Cubature Atlas numerical search",
            method="Warm thinning of a higher-degree fully symmetric equal-weight angular shell set and refit of analytic invariant harmonic moments. " + source.get("method", ""),
            reproduce=dict(script="code/ball_equal_shell_warm.py", seed=seeds, command=command),
            nodes=x.tolist(), weights=weights.tolist(),
        )
        write_rule(a.out / (name + ".json"), rec)
        print("FOUND", name, "shells", len(output), "sep", sep, flush=True)
        cap = count - 1
        return True
    while time.monotonic() < end and cap >= a.min_n:
        # Preserve the selected angular orbit types and starting radii;
        # choose complete orbits from a fully symmetric higher-degree rule.
        target = int(rng.integers(max(a.min_n, cap - 35), cap + 1))
        order = rng.permutation(len(orig))
        start = []
        n = 0
        for i in order:
            o = orig[i]
            k = bs.TYPES[o.kind][2]
            if n + k <= target:
                start.append(bs.Orbit(o.kind, o.params.copy(), 1 / target))
                n += k
        if n < a.min_n or sum(len(o.params) for o in start) < system.K - 1:
            continue
        output, error = fit(system, start, maxeval=350, deadline=min(end, time.monotonic() + 3))
        if error < best:
            best = error
            print("best", n, best, flush=True)
        if output is None or not save(output):
            continue
        while time.monotonic() < end:
            accepted = False
            for i in rng.permutation(len(output)):
                if time.monotonic() >= end:
                    break
                trial = output[:i] + output[i + 1:]
                if bh.count(trial) < a.min_n:
                    continue
                new, _ = fit(system, trial, maxeval=300, deadline=min(end, time.monotonic() + 3))
                if new and save(new):
                    output = new
                    accepted = True
                    break
            if not accepted:
                break
    print("best", best, flush=True)


if __name__ == "__main__":
    main()
