"""Reduce compact PI prism rules by D3h orbit replacement or smooth mass fading.

Examples:
    python code/prism_literature_reduce.py --mode symmetric --degree 9 --target 59 \
        --from-rule rules/literature/3d/diallo_worku_2026/prism/CA-W3-09-60-PI-DW.json --out results
    python code/prism_literature_reduce.py --mode mirror --degree 16 --target 263 \
        --from-rule rules/literature/3d/diallo_worku_2026/prism/CA-W3-16-264-PI-DW.json --out results
"""
from search_memory import dense_element_budget
import argparse
import itertools
from pathlib import Path
import shlex
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.special import softmax

import prism_orthogonal_search as orthogonal
import prism_pi_warm as mirror
from rule_io import load_rule, write_rule
import build_atlas as atlas

FAMILY_SYM = "minimal_fully_symmetric"
FAMILY_PI = "minimal_pointcount_for_degree_n_PI"


def save_candidate(args, source, nodes, weights, method, family):
    """Emit an independently checked numerical candidate; CI owns the proof."""
    X = np.asarray(nodes)
    W = np.asarray(weights)
    n = len(W)
    if n > args.target or n >= len(source["weights"]):
        return False
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(W)):
        return False
    if W.min() <= 0 or atlas.margin("prism", X) <= 0:
        return False
    if n > 1 and cKDTree(X).query(X, k=2)[0][:, 1].min() < 1e-6:
        return False
    residual = atlas.moment_residual("prism", args.degree, X, W)
    if residual >= 3e-14:
        return False
    if family == FAMILY_SYM:
        if atlas.rule_symmetry_key(dict(domain="prism", nodes=X, weights=W)) != "full":
            return False
    suffix = "MSYM" if family == FAMILY_SYM else "MPC"
    rid = f"CA-W3-{args.degree:02d}-{n}-PI-{suffix}"
    cmd = shlex.join([
        "python", "code/prism_literature_reduce.py", "--mode", args.mode,
        "--from-rule", str(args.from_rule), "--degree", str(args.degree),
        "--target", str(args.target), "--seconds", str(args.seconds),
        "--tries", str(args.tries), "--seed", str(args.seed), "--out", "results",
    ])
    old = source.get("reproduce", {})
    command = " && ".join(filter(None, [old.get("command"), cmd]))
    old_seed = old.get("seed")
    seed = args.seed if old_seed is None else old_seed
    rule = dict(
        id=rid, domain="prism", dimension=3, degree=args.degree, points=n,
        quality="PI", family=family, origin="found", status="proposed",
        author="Cubature Atlas numerical search",
        method=method + " " + source.get("method", ""),
        reproduce=dict(script="code/prism_literature_reduce.py", seed=seed, command=command),
        nodes=X.tolist(), weights=W.tolist(),
    )
    if source.get("source"):
        rule["source"] = source["source"]
    if family == FAMILY_SYM:
        rule["symmetry"] = "full"
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / (rid + ".json")
    temporary = path.with_suffix(".tmp")
    write_rule(temporary, rule)
    temporary.replace(path)
    print("Accepted", rid, f"monomial residual {residual:.3g}", flush=True)
    return True


def orbit_type(row):
    """Return free barycentric directions (0, 1, 2) and reflection flag."""
    a, b, c, z, _ = row
    return (0 if a == c else 1 if a == b or b == c else 2, int(z != 0))


def orbit_size(kind):
    t, h = kind
    return (1, 3, 6)[t] * (1 + h)


def new_orbit(row, kind, rng, jitter):
    a, b, c, z, w = row
    t, h = kind
    if t == 0:
        bary = np.repeat(1 / 3, 3)
    elif t == 1:
        if b - a < c - b:
            bary = np.array([(a + b) / 2, (a + b) / 2, c])
        else:
            bary = np.array([a, (b + c) / 2, (b + c) / 2])
        if rng.random() < .30:
            i = (0, 1) if b - a >= c - b else (1, 2)
            bary = np.array([a, b, c])
            bary[list(i)] = bary[list(i)].mean()
        bary = (1 - jitter) * bary + jitter / 3
    else:
        bary = (1 - jitter) * np.array([a, b, c]) + jitter * rng.dirichlet([1, 1, 1])
    height = 0.0
    if h:
        height = z * (1 - jitter) + jitter * rng.uniform(.15, .95) if z else rng.uniform(.10, .85)
    return np.array([*bary, height, w])


def combinations_at_count(n):
    types = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    for k in range(1, 4):
        for ts in itertools.combinations_with_replacement(types, k):
            if ts.count((0, 0)) <= 1 and sum(map(orbit_size, ts)) == n:
                yield ts


def perturb(rows, rng, eps):
    out = []
    for a, b, c, z, w in rows:
        t, h = orbit_type((a, b, c, z, w))
        xyz = np.array([a, b, c])
        if t == 2:
            xyz = (1 - eps) * xyz + eps * rng.dirichlet([2, 2, 2])
        elif t == 1:
            k = rng.uniform(-.7, .7)
            v = np.log(xyz) + eps * k * np.array([1, 1, -2] if a == b else [-2, 1, 1])
            xyz = np.exp(v - max(v))
            xyz /= xyz.sum()
        if h:
            z = min(.9999, max(.001, z + eps * rng.uniform(-.3, .3)))
        out.append([*xyz, z, w * np.exp(eps * rng.normal())])
    out = np.array(out)
    out[:, 4] /= out[:, 4].sum()
    return out


def symmetric_reduce(args, src, deadline):
    rows = orthogonal.orbits(src["nodes"], src["weights"])
    s = orthogonal.System(args.degree)
    n = len(src["weights"])
    rng = np.random.default_rng(args.seed)
    if len(orthogonal.expand(rows)[1]) != n:
        raise ValueError("source is not a D3h orbit layout")
    if s.K * (s.K + 8 * len(rows)) > dense_element_budget():
        raise ValueError("invariant system exceeds dense budget")
    attempts = 0

    def test(new, label):
        nonlocal attempts
        N = len(orthogonal.expand(new)[1])
        nv = sum(len(d) + 1 + z for d, z in orthogonal.directions(new))
        if N > args.target or nv < s.K or attempts >= args.tries:
            return False
        if sum(orbit_type(row) == (0, 0) for row in new) > 1:
            return False
        for i, j in itertools.combinations(range(len(new)), 2):
            if np.linalg.norm(new[i, :4] - new[j, :4]) < 1e-8:
                return False
        attempts += 1
        print(f"Trial {attempts}: N={N}, variables={nv}, {label}", flush=True)
        result = orthogonal.fit(s, new, min(deadline, time.monotonic() + 12), max_nfev=350)
        if result is None:
            return False
        X, W = orthogonal.expand(result)
        if len(W) != N:
            return False
        method = f"Orthogonal D3h Dubiner/Legendre orbit refit from {src['id']}; {label}."
        return save_candidate(args, src, X, W, method, FAMILY_SYM)

    # Explore one- and two-orbit changes, including 1+2 -> 2 and 6 -> 3+2.
    # Ranking uses changed mass, number of replacement orbits and locality.
    tests = []
    for k in (1, 2):
        for inds in itertools.combinations(range(len(rows)), k):
            old = sum(orbit_size(orbit_type(rows[i])) for i in inds)
            for ts in combinations_at_count(old - (n - args.target)):
                orig = rows[list(inds)]
                rest = np.delete(rows, inds, axis=0)
                if sum(orbit_type(row) == (0, 0) for row in rest) + ts.count((0, 0)) > 1:
                    continue
                nvar = sum(len(d) + 1 + z for d, z in orthogonal.directions(rest))
                nvar += sum(t + z + 1 for t, z in ts)
                if nvar < s.K:
                    continue
                if k == 1:
                    score = orig[0, 4] + .1 * max(0, len(ts) - 1)
                else:
                    score = orig[:, 4].sum() + .12 * max(0, len(ts) - k) + .2
                tests.append((score, inds, ts))
    tests.sort()
    print(f"{len(tests)} replacement layouts, {s.K} invariant equations", flush=True)
    for i, row in enumerate(rows):
        if orbit_size(orbit_type(row)) == n - args.target:
            keep = np.delete(rows, i, axis=0)
            for eps in (0., .025, .075, .15, .25, .4):
                if time.monotonic() >= deadline or attempts >= args.tries:
                    return False
                if test(perturb(keep, rng, eps), f"delete {i} jitter {eps}"):
                    return True
    for repeat in range(5):
        for _, inds, ts in tests[:80]:
            if time.monotonic() >= deadline or attempts >= args.tries:
                return False
            rest = np.delete(rows, inds, axis=0)
            orig = rows[list(inds)]
            ordered = sorted(ts, key=orbit_size, reverse=True)
            news = []
            for j, kind in enumerate(ordered):
                base = orig[min(j, len(orig) - 1)]
                news.append(new_orbit(base, kind, rng, .075 + repeat * .02))
            news = np.array(news)
            news[:, 4] *= orig[:, 4].sum() / news[:, 4].sum()
            new = np.vstack([rest, news])
            if repeat:
                new = perturb(new, rng, .03 * repeat)
            if test(new, f"replace {inds} with {ts} repeat={repeat}"):
                return True
    return False


def encode(rows, pairs):
    """Use simplex logits, height arctanh, and log total orbit mass."""
    v = np.zeros_like(rows)
    v[:, :2] = np.log(rows[:, :2] / (1 - rows[:, 0] - rows[:, 1])[:, None])
    v[pairs, 2] = np.arctanh(rows[pairs, 2])
    v[:, 3] = np.log(rows[:, 3])
    return v


def decode(v, pairs, index, mass):
    rows = np.zeros_like(v)
    rows[:, :2] = softmax(np.c_[v[:, :2], np.zeros(len(v))], axis=1)[:, :2]
    rows[pairs, 2] = np.tanh(v[pairs, 2])
    rows[:, 3] = np.exp(v[:, 3])
    if index is not None:
        rows[index, 3] = mass
    return rows


def mirror_jacobian(s, rows, pairs, index):
    """Chain physical orthogonal-moment derivatives through the interior map."""
    J, active = s.jacobian(rows, pairs)
    Jr = np.zeros((len(s.target), len(rows), 4))
    Jr[:, active] = J
    x, y, z, w = rows.T
    x0 = Jr[:, :, 0].copy()
    y0 = Jr[:, :, 1].copy()
    Jr[:, :, 0] = x0 * (x * (1 - x)) - y0 * (x * y)
    Jr[:, :, 1] = y0 * (y * (1 - y)) - x0 * (x * y)
    Jr[:, :, 2] *= 1 - z * z
    Jr[:, :, 3] *= w
    if index is not None:
        active[index, 3] = False
    return Jr[:, active], active


def fade_fit(s, v, pairs, index, mass, deadline, max_iters=50):
    v = v.copy()
    rows = decode(v, pairs, index, mass)
    r = s.residual(rows)
    mu = 1e-8
    for _ in range(max_iters):
        if time.monotonic() >= deadline:
            return None, np.linalg.norm(r)
        if max(abs(r)) < 5e-14:
            return v, np.linalg.norm(r)
        J, active = mirror_jacobian(s, rows, pairs, index)
        scales = 1 / np.maximum(np.linalg.norm(J, axis=0), .005)
        A = J * scales
        G = A @ A.T
        diag = np.maximum(np.diag(G), 1e-8)
        f = np.linalg.norm(r)
        ok = False
        for retry in range(10):
            H = G.copy()
            H.flat[::len(H) + 1] += mu * diag
            try:
                step = scales * (A.T @ cho_solve(cho_factor(H, check_finite=False), -r, check_finite=False))
            except np.linalg.LinAlgError:
                mu *= 10
                continue
            delta = np.zeros_like(v)
            delta[active] = step
            # A bounded movement in the interior coordinates prevents a
            # single near-boundary point from blocking every other update.
            delta *= min(1., .75 / max(1e-30, np.max(abs(delta))))
            for t in (1., .5, .25, .125, .0625):
                vt = v + t * delta
                if np.max(abs(vt)) > 20 or np.any(vt[pairs, 2] <= 0):
                    continue
                rt = decode(vt, pairs, index, mass)
                rr = s.residual(rt)
                if np.linalg.norm(rr) < f:
                    v, rows, r = vt, rt, rr
                    mu = max(1e-14, mu * .25)
                    ok = True
                    break
            if ok:
                break
            mu *= 10
        if not ok:
            break
    return (v if max(abs(r)) < 5e-14 else None), np.linalg.norm(r)


def mirror_reduce(args, src, deadline):
    rows, pairs, reflected = mirror.representatives(src["nodes"], src["weights"])
    if not reflected:
        raise ValueError("mirror reduction needs z-reflection pairs")
    s = mirror.System(args.degree, True)
    if len(s.target) * (len(s.target) + 4 * len(rows)) > dense_element_budget():
        raise ValueError("mirror system exceeds dense budget")
    v = encode(rows, pairs)
    J, active = mirror_jacobian(s, rows, pairs, None)
    if J.shape[1] <= J.shape[0]:
        print("No free direction for null-space mass continuation", flush=True)
        return False
    _, singular, V = np.linalg.svd(J, full_matrices=True)
    null = V[len(singular):]
    leverage = np.sum(null ** 2, axis=0)
    wcols = (np.cumsum(active.flatten()) - 1).reshape(active.shape)[:, 3]
    scores = leverage[wcols]
    # The log-mass columns already incorporate relative mass. Large null-space
    # leverage identifies a mass that can change without altering moments.
    order = np.argsort(-scores)
    seen = set()
    for index in order:
        symmetry_key = tuple(np.round([
            *sorted([rows[index, 0], rows[index, 1], 1 - rows[index, 0] - rows[index, 1]]),
            rows[index, 2],
        ], 8))
        if symmetry_key in seen:
            continue
        if len(src["weights"]) - 1 - int(pairs[index]) > args.target:
            continue
        # The source may have greater symmetry than the mirror problem.
        # Avoid retrying equivalent barycentric permutations of an orbit.
        seen.add(symmetry_key)
        if len(seen) > args.tries or time.monotonic() >= deadline:
            break
        limit = min(deadline, time.monotonic() + 2 * args.seconds / args.tries)
        start = rows[index, 3]
        print(f"Fade orbit {index}, pair={pairs[index]}, mass={start:.5g}, leverage={scores[index]:.5g}", flush=True)
        vv = v.copy()
        fraction = 1.
        step = .08
        while fraction > 0 and time.monotonic() < limit:
            next_fraction = max(0., fraction - step)
            sol, residual = fade_fit(s, vv, pairs, index, start * next_fraction, limit)
            if sol is not None:
                vv = sol
                fraction = next_fraction
                step = min(.3, step * 1.6)
                print(f"  fraction {fraction:.5g}, residual {residual:.3g}", flush=True)
            else:
                step *= .5
                print(f"  retry {next_fraction:.5g}, residual {residual:.3g}", flush=True)
                if step < .002:
                    break
        if fraction == 0.:
            rr = decode(vv, pairs, index, 0.)
            keep = np.arange(len(rr)) != index
            rr, pp = rr[keep], pairs[keep]
            if not mirror.valid(args.degree, rr, pp, True):
                continue
            X, W = mirror.expand(rr, pp)
            method = (
                f"Smooth interior z-reflected continuation from {src['id']}, "
                "reducing a representative mass to zero while allowing its coordinates to move."
            )
            if save_candidate(args, src, X, W, method, FAMILY_PI):
                return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("symmetric", "mirror"), required=True)
    parser.add_argument("--from-rule", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=360)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--tries", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.degree, args.target, args.seconds, args.tries) <= 0:
        parser.error("positive degree, target, time and attempt budgets required")
    src = load_rule(args.from_rule)
    X = np.asarray(src["nodes"])
    W = np.asarray(src["weights"])
    if src.get("domain") != "prism" or src.get("quality") != "PI":
        parser.error("positive interior prism source required")
    if src["degree"] < args.degree or len(W) <= args.target:
        parser.error("source must have sufficient degree and more points than target")
    if W.min() <= 0 or atlas.margin("prism", X) <= 0:
        parser.error("source must be strictly interior and have positive weights")
    if args.mode == "symmetric" and atlas.rule_symmetry_key(src) != "full":
        parser.error("symmetric mode requires full D3h symmetry")
    end = time.monotonic() + args.seconds
    fit = symmetric_reduce if args.mode == "symmetric" else mirror_reduce
    if not fit(args, src, end):
        print("No valid smaller rule found", flush=True)


if __name__ == "__main__":
    main()
