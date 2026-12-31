"""Refit signed-permutation Gaussian orbits after nearby stratum demotions."""
import argparse
import itertools
import shlex
import time
from pathlib import Path
import numpy as np
from gaussian_symmetric_search import (
    DOMAINS, FAMILY, starts_from_rule, equations, parameters, invariant_system,
    orbit_size, orbit_types, layout_points, fit, valid, atlas_symmetry,
)
from rule_io import write_rule
from gaussian_equal_row_newton import replay_seeds

def projected(d, typ, source, mass, rng):
    """Match the donor's absolute coordinates, with mild radial rescaling."""
    nzeros = d - sum(typ)
    cuts = np.cumsum([nzeros] + list(typ))
    if typ:
        x = np.asarray([np.sqrt(np.mean(source[a:b] ** 2))
                        for a, b in zip(cuts[:-1], cuts[1:])])
        x = np.sort(np.maximum(x * rng.lognormal(0, .07, len(x)), .03))
        rad = np.sqrt(np.dot(typ, x * x))
        x *= np.linalg.norm(source) / max(rad, 1e-12) * rng.uniform(.86, 1.14)
        gaps = np.maximum(np.diff(np.r_[0., x]), 1e-4)
    else:
        gaps = np.empty(0)
    return np.r_[gaps, mass]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=70)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from rule_io import load_rule
    src = load_rule(a.source)
    dom, q = src["domain"], src["degree"]
    d = DOMAINS[dom]
    layout, z, _ = starts_from_rule(a.source, d)
    eq = equations(d, q)
    end = time.monotonic() + a.seconds
    cap = src["points"]
    types = orbit_types(d)
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    all_repls = [r for k in (1, 2, 3) for r in itertools.combinations_with_replacement(types, k)]
    tried = set()
    while time.monotonic() < end:
        chunks = np.split(z, np.cumsum([len(x) + 1 for x in layout])[:-1])
        choices = []
        for i, t in enumerate(layout):
            old_size = orbit_size(d, t)
            for rep in all_repls:
                new_size = sum(orbit_size(d, r) for r in rep)
                if new_size >= old_size or len(z) - len(chunks[i]) + sum(len(r) + 1 for r in rep) < len(eq):
                    continue
                if layout.count(()) - int(t == ()) + rep.count(()) > 1:
                    continue
                if (i, rep) not in tried:
                    choices.append((i, rep, old_size - new_size))
        if not choices:
            tried.clear()
            continue
        # Prefer saving significant node counts without excessive orbit replacements.
        idx = min(range(len(choices)), key=lambda j:
                  -(choices[j][2] * rng.lognormal(0, .65)) / len(choices[j][1]) ** .5)
        i, rep, savings = choices[idx]
        tried.add((i, rep))
        donor = np.repeat(np.cumsum(chunks[i][:-1]), layout[i])
        donor = np.r_[np.zeros(d - len(donor)), donor]
        masses = rng.dirichlet(np.full(len(rep), 3.)) * chunks[i][-1]
        chunk = [projected(d, t, donor, m, rng) for t, m in zip(rep, masses)]
        ll = layout[:i] + layout[i + 1:] + list(rep)
        u = np.concatenate(chunks[:i] + chunks[i + 1:] + chunk)
        u, norm = fit(ll, d, q, eq, np.maximum(u, 1e-15), min(end, time.monotonic() + 3.5))
        n = cap - savings
        print("demote", n, layout[i], rep, norm, flush=True)
        if u is None:
            continue
        result = valid(dom, q, ll, u)
        if result is None:
            continue
        x, w = result
        rid = f"CA-E{d}-{q:02d}-{n}-PI-MSYM"
        old = src.get("reproduce", {})
        cmd = shlex.join(["python", "code/gaussian_symmetric_demote.py", "--source", str(a.source),
                          "--seed", str(a.seed), "--seconds", str(a.seconds), "--out", str(a.out)])
        rule = dict(id=rid, family=FAMILY, domain=dom, dimension=d, degree=q, points=n,
                    quality="PI", nodes=x.tolist(), weights=w.tolist(), status="proposed",
                    author="Cubature Atlas numerical search", origin="found",
                    method="Nearby signed-permutation stratum projection and positive invariant Hermite reoptimization. " + src["method"],
                    reproduce=dict(script="code/gaussian_symmetric_demote.py",
                                   seed=replay_seeds(old.get("seed"), a.seed),
                                   command=old.get("command", "") + " && " + cmd))
        if not atlas_symmetry.best_symmetric_rule(rule):
            continue
        write_rule(a.out / (rid + ".json"), rule)
        print("FOUND", rid, flush=True)
        layout, z, cap = ll, u, n
        tried.clear()

if __name__ == "__main__":
    main()
