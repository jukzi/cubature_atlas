"""Search for rules on the unit disk with a cyclic symmetry group C_k: a centre point (optional) and m free orbits of k nodes.

The equations are the moments of z^a conj(z)^b with a - b divisible by k and a + b <= n (all other moments vanish for a
C_k-invariant rule); the unknowns are the weight, radius and angle of each orbit.  Deterministic starts (a fixed seed):
radii at the quantiles of the area, a seeded random scatter of the angles; bounded Levenberg-Marquardt.

    python code/disk_cyclic.py --degree 11 --k 2 --orbits 13 --out /tmp/rules
"""
import argparse
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))


def equations(n, k):
    return [(a, b) for b in range(n + 1) for a in range(b, n + 1 - b) if (a - b) % k == 0]


def residual_function(n, k, centre, m):
    eq = equations(n, k)

    def F(u):
        w0 = u[0] if centre else 0.0
        i = 1 if centre else 0
        w, r, th = u[i:i + 3 * m:3], u[i + 1:i + 3 * m:3], u[i + 2:i + 3 * m:3]
        res = []
        for a, b in eq:
            val = k * np.sum(w * r ** (a + b) * np.exp(1j * (a - b) * th))
            if a == b:
                res.append(val.real + (w0 if a == 0 else 0.0) - math.pi / (a + 1))
            else:
                res.append(val.real)
                res.append(val.imag)
        return np.array(res)
    return F, len(eq)


def unknowns(centre, m):
    return (1 if centre else 0) + 3 * m


def equations_count(n, k):
    return sum(1 if a == b else 2 for a, b in equations(n, k))


def solve(n, k, centre, m, seed=1, tries=60, tol=1e-24):
    """Returns (cost, u) of the best try; u = [w0] + [w, r, theta] * m"""
    F, _ = residual_function(n, k, centre, m)
    rng = np.random.default_rng(seed)
    lo, hi = [], []
    if centre:
        lo.append(1e-6); hi.append(10)
    for _ in range(m):
        lo += [1e-6, 0.0, -10]; hi += [10, 1.0, 10]
    best = None
    for _t in range(tries):
        u = []
        if centre:
            u.append(math.pi / (k * m + 1) * rng.uniform(.5, 1.5))
        for j in range(m):
            u += [math.pi / (k * m + centre) * rng.uniform(.5, 1.5), math.sqrt((j + .5) / m) * rng.uniform(.85, 1.0),
                  rng.uniform(0, 2 * math.pi / k)]
        s = least_squares(F, np.array(u), bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400)
        if best is None or s.cost < best.cost:
            best = s
        if s.cost < tol:
            break
    return best.cost, best.x


def nodes_of(k, centre, m, u):
    nodes, weights = [], []
    i = 0
    if centre:
        nodes.append([0.0, 0.0]); weights.append(float(u[0])); i = 1
    for j in range(m):
        w, r, th = u[i + 3 * j:i + 3 * j + 3]
        for q in range(k):
            a = th + 2 * math.pi * q / k
            nodes.append([float(r * math.cos(a)), float(r * math.sin(a))]); weights.append(float(w))
    return nodes, weights


def write_rule(n, k, centre, m, u, out):
    from rule_io import dumps_rule
    import atlas_symmetry
    nodes, weights = nodes_of(k, centre, m, u)
    N = len(nodes)
    rule = {"id": "CA-B2-%02d-%d-PI-MPC" % (n, N), "family": "minimal_pointcount_for_degree_n_PI", "domain": "disk",
            "dimension": 2, "degree": n, "points": N, "quality": "PI", "origin": "found",
            "method": "Cyclic orbit search on the unit disk (code/disk_cyclic.py): group C_%d, %s%d free orbits, deterministic start, bounded Levenberg-Marquardt on the invariant moment equations" % (k, "centre and " if centre else "", m),
            "author": "Claude (AI-assisted)",
            "reproduce": {"script": "code/disk_cyclic.py", "seed": 1, "command": "python code/disk_cyclic.py --degree %d --k %d --orbits %d%s" % (n, k, m, " --centre" if centre else "")},
            "status": "proven", "nodes": nodes, "weights": weights}
    rule["symmetry"] = atlas_symmetry.rule_symmetry_key(rule)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, rule["id"] + ".json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps_rule(rule).rstrip("\n") + "\n")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--orbits", type=int, required=True)
    ap.add_argument("--centre", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cost, u = solve(a.degree, a.k, int(a.centre), a.orbits, a.seed)
    nodes, weights = nodes_of(a.k, int(a.centre), a.orbits, u)
    rmax = max(math.hypot(x, y) for x, y in nodes)
    print("N=%d cost=%.1e min weight=%.3e max radius=%.6f" % (len(nodes), cost, min(weights), rmax))
    if cost < 1e-24 and min(weights) > 0 and rmax <= 1 and a.out:
        print(write_rule(a.degree, a.k, int(a.centre), a.orbits, u, a.out))


if __name__ == "__main__":
    main()
