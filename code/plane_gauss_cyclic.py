"""Search for rules on the plane with weight exp(-r^2) and a cyclic symmetry group C_k (domain plane_gauss).

A centre point (optional) and m free orbits of k nodes.  The equations are the moments of z^a conj(z)^b with a - b divisible by k and
a + b <= n (all others vanish for a C_k-invariant rule); with t = r^2 the target is  k sum w t^((a+b)/2) e^(i(a-b)theta) = pi Gamma((a+b)/2+1)
for a = b and 0 otherwise.  Unknowns per orbit: weight, t = r^2 (positive, so all nodes exist), angle.  Deterministic start (fixed seed):
t at the quantiles of the Gamma(1) law scaled to the Gauss-Laguerre range, seeded angles; bounded least squares, relative equations.
Then orbits are removed one by one (smallest weight first) while the system stays solvable.

    python code/plane_gauss_cyclic.py --degree 11 --k 4 [--centre] [--orbits M] [--out DIR]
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


def make_F(n, k, centre, m):
    eq = equations(n, k)
    scale = [math.pi * math.gamma((a + b) / 2 + 1) for a, b in eq]
    A = np.array([a for a, b in eq]); B = np.array([b for a, b in eq]); S = np.array(scale)

    def F(u):
        w0 = u[0] if centre else 0.0
        i = 1 if centre else 0
        w, t, th = u[i:i + 3 * m:3], u[i + 1:i + 3 * m:3], u[i + 2:i + 3 * m:3]
        res = []
        for j, (a, b) in enumerate(eq):
            val = k * np.sum(w * t ** ((a + b) / 2) * np.exp(1j * (a - b) * th))
            if a == b:
                res.append((val.real + (w0 if a == 0 else 0.0) - S[j]) / S[j])
            else:
                res.append(val.real / S[j]); res.append(val.imag / S[j])
        return np.array(res)
    return F


def count_eq(n, k):
    return sum(1 if a == b else 2 for a, b in equations(n, k))


def solve(n, k, centre, m, u0=None, seed=1, tries=30, tol=1e-26):
    F = make_F(n, k, centre, m)
    rng = np.random.default_rng(seed)
    tmax = 2.0 * n + 12
    lo, hi = [], []
    if centre:
        lo.append(1e-9); hi.append(10)
    for _ in range(m):
        lo += [1e-12, 1e-6, -10]; hi += [10, tmax + 10, 10]
    best = None
    for _t in range(tries):
        if u0 is not None and _t == 0:
            u = np.array(u0, float)
        else:
            u = []
            if centre:
                u.append(math.pi / (k * m + 1) * rng.uniform(.5, 1.5))
            for j in range(m):
                q = (j + .5) / m
                u += [math.pi / (k * m + centre) * rng.uniform(.5, 1.5), -math.log(1 - q * (1 - math.exp(-tmax / 2))) * rng.uniform(.9, 1.1),
                      rng.uniform(0, 2 * math.pi / k)]
            u = np.array(u)
        s = least_squares(F, u, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=300)
        if best is None or s.cost < best.cost:
            best = s
        if s.cost < tol:
            break
    return best.cost, best.x


def reduce_orbits(n, k, centre, m, u, tol=1e-26):
    """Drop the orbit of smallest weight while the system can still be solved (warm start)."""
    while m > 1:
        i0 = 1 if centre else 0
        order = np.argsort([u[i0 + 3 * j] for j in range(m)])
        done = False
        for j in order[:3]:
            keep = [x for jj in range(m) if jj != j for x in u[i0 + 3 * jj:i0 + 3 * jj + 3]]
            u2 = (list(u[:1]) if centre else []) + keep
            cost, x = solve(n, k, centre, m - 1, u0=u2, tries=1, tol=tol)
            if cost < tol:
                m, u, done = m - 1, x, True
                break
        if not done:
            break
    return m, u


def nodes_of(k, centre, m, u):
    nodes, weights = [], []
    i = 0
    if centre:
        nodes.append([0.0, 0.0]); weights.append(float(u[0])); i = 1
    for j in range(m):
        w, t, th = u[i + 3 * j:i + 3 * j + 3]
        r = math.sqrt(t)
        for q in range(k):
            a = th + 2 * math.pi * q / k
            nodes.append([float(r * math.cos(a)), float(r * math.sin(a))]); weights.append(float(w))
    return nodes, weights


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--centre", action="store_true")
    ap.add_argument("--orbits", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    n, k, c = a.degree, a.k, int(a.centre)
    m = a.orbits or int(math.ceil((count_eq(n, k) - c) / 3.0)) + 1
    cost, u = solve(n, k, c, m, seed=a.seed)
    print("start m=%d N=%d cost=%.1e" % (m, k * m + c, cost), flush=True)
    if cost > 1e-24:
        return
    m, u = reduce_orbits(n, k, c, m, u)
    nodes, weights = nodes_of(k, c, m, u)
    print("DEGREE %d k=%d N=%d min w=%.3e max r=%.4f" % (n, k, len(nodes), min(weights), max(math.hypot(*p) for p in nodes)), flush=True)
    if a.out:
        import json
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "gauss_d%d_k%d_N%d.json" % (n, k, len(nodes))), "w") as fh:
            json.dump({"degree": n, "k": k, "centre": c, "nodes": nodes, "weights": weights}, fh)


if __name__ == "__main__":
    main()
