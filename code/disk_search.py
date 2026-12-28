"""Search for symmetric cubature rules on the unit disk (domain "disk").

A rule with the symmetry group D_k (rotations by 2 pi / k and the reflection in the x axis) is a union of orbits: the centre
(1 node), orbits on the positive x axis ("axis A", k nodes), orbits on the axis at the angle pi / k ("axis B", k nodes) and
free orbits (2 k nodes).  Exactness is required for the D_k-invariant Zernike functions R_l^m(r) cos(m phi) with k | m, l <= n.
The start is deterministic: the radii of the orbits are the quantiles of the area measure, the angles of the free orbits are
staggered.  The solver is a bounded Levenberg-Marquardt (trf) on the invariant equations.

    python code/disk_search.py --degree 9 --k 4 --out rules_out
"""
import argparse
import json
import math
import os
import sys
from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.special import eval_jacobi
from disk_moment_kernels import orbit_rows,orbit_rows_fast,ring_rows,ring_rows_fast

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))


def rows_of(n, k):
    return [(l, m) for l in range(n + 1) for m in range(l % 2, l + 1, 2) if m % k == 0]


def radial(l, m, r, deriv=False):
    """R_l^m(r) = r^m P_q^(0,m)(2 r^2 - 1), q = (l - m) / 2 (and its derivative)."""
    q = (l - m) // 2
    x = 2 * r * r - 1
    P = eval_jacobi(q, 0, m, x)
    val = r ** m * P
    if not deriv:
        return val
    dP = (q + m + 1) / 2.0 * eval_jacobi(q - 1, 1, m + 1, x) if q >= 1 else 0.0 * x
    dm = m * r ** (m - 1) * P if m >= 1 else 0.0 * r
    return val, dm + r ** m * dP * 4 * r


def structure_nodes(st, k):
    c, a, b, f = st
    return c + k * (a + b) + 2 * k * f


def unknown_count(st):
    c, a, b, f = st
    return c + 2 * a + 2 * b + 3 * f


class Problem:
    def __init__(self, n, k, st):
        self.n, self.k, self.st = n, k, st
        self.rows = rows_of(n, k)
        self.c, self.a, self.b, self.f = st

    def unpack(self, u):
        c, a, b, f = self.st
        p = 0
        wc = u[p:p + c]
        p += c
        A = u[p:p + 2 * a].reshape(a, 2)
        p += 2 * a
        B = u[p:p + 2 * b].reshape(b, 2)
        p += 2 * b
        F = u[p:p + 3 * f].reshape(f, 3)
        return wc, A, B, F

    def residual(self, u):
        k = self.k
        wc, A, B, F = self.unpack(u)
        if orbit_rows_fast is not None:
            return orbit_rows(self.rows,k,wc,A,B,F,False)[0]
        out = np.zeros(len(self.rows))
        for i, (l, m) in enumerate(self.rows):
            s = 0.0
            for w in wc:
                s += w * (1.0 if l == 0 else (radial(l, m, 0.0) if m == 0 else 0.0))
            for w, r in A:
                s += k * w * radial(l, m, r)
            for w, r in B:
                s += k * w * radial(l, m, r) * (-1) ** (m // k)
            for w, r, th in F:
                s += 2 * k * w * radial(l, m, r) * math.cos(m * th)
            out[i] = s - (math.pi if l == 0 else 0.0)
        return out

    def bounds(self):
        c, a, b, f = self.st
        lo, hi = [], []
        lo += [1e-9] * c
        hi += [np.inf] * c
        for _ in range(a + b):
            lo += [1e-9, 0.0]
            hi += [np.inf, 1.0]
        for _ in range(f):
            lo += [1e-9, 0.0, -math.pi / self.k]
            hi += [np.inf, 1.0, 2 * math.pi / self.k]
        return np.array(lo), np.array(hi)

    def start(self):
        c, a, b, f = self.st
        N = structure_nodes(self.st, self.k)
        R = c + a + b + f
        rs = [math.sqrt((i + 0.5) / R) * 0.97 for i in range(R)]
        w0 = math.pi / N
        u = []
        i = 0
        u += [w0] * c
        # orbits are dealt to the radii from the outside in, free orbits first, so that every type reaches the boundary region
        order = ["F"] * f + ["A", "B"] * (a + b)
        kinds = {"A": a, "B": b}
        seq = []
        na, nb = a, b
        for t in order:
            if t == "F":
                seq.append("F")
            elif t == "A" and na:
                seq.append("A")
                na -= 1
            elif t == "B" and nb:
                seq.append("B")
                nb -= 1
        while na:
            seq.append("A")
            na -= 1
        while nb:
            seq.append("B")
            nb -= 1
        radii = sorted(rs[c:], reverse=True)
        pa, pb, pf = [], [], []
        for j, t in enumerate(seq):
            r = radii[j]
            if t == "A":
                pa += [w0 * self.k, r]
            elif t == "B":
                pb += [w0 * self.k, r]
            else:
                th = (0.37 + 0.618 * j) % 1.0 * math.pi / self.k
                pf += [w0 * 2 * self.k, r, th]
        return np.array(u + pa + pb + pf)

    def nodes(self, u):
        k = self.k
        wc, A, B, F = self.unpack(u)
        X, W = [], []
        for w in wc:
            X.append([0.0, 0.0])
            W.append(w)
        for w, r in A:
            for j in range(k):
                t = 2 * math.pi * j / k
                X.append([r * math.cos(t), r * math.sin(t)])
                W.append(w)
        for w, r in B:
            for j in range(k):
                t = 2 * math.pi * j / k + math.pi / k
                X.append([r * math.cos(t), r * math.sin(t)])
                W.append(w)
        for w, r, th in F:
            for j in range(k):
                for s in (1, -1):
                    t = 2 * math.pi * j / k + s * th
                    X.append([r * math.cos(t), r * math.sin(t)])
                    W.append(w)
        return X, W


def structures(n, k, max_nodes):
    """Orbit structures (centre, axis A, axis B, free) with at least as many unknowns as equations, by node count."""
    neq = len(rows_of(n, k))
    out = []
    for c in (0, 1):
        for f in range(0, max_nodes // (2 * k) + 1):
            for a in range(0, 8):
                for b in range(0, 8 if k >= 1 else 1):
                    st = (c, a, b, f)
                    N = structure_nodes(st, k)
                    if N < 1 or N > max_nodes or unknown_count(st) < neq:
                        continue
                    out.append((N, st))
    out.sort(key=lambda t: (t[0], -t[1][3]))
    return out


def solve(n, k, st):
    P = Problem(n, k, st)
    lo, hi = P.bounds()
    u0 = np.clip(P.start(), lo + 1e-12, np.where(np.isfinite(hi), hi - 1e-12, np.inf))
    sol = least_squares(P.residual, u0, bounds=(lo, hi), method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400)
    return P, sol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--max-nodes", type=int, default=0)
    ap.add_argument("--tries", type=int, default=6, help="orbit structures tried per node count")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    n, k = args.degree, args.k
    maxn = args.max_nodes or (n + 1) * (n + 2) // 2
    for N, st in structures(n, k, maxn):
        P, sol = solve(n, k, st)
        res = float(np.abs(sol.fun).max())
        print("N=%d structure %s residual %.2e" % (N, st, res), flush=True)
        if res < 1e-13:
            X, W = P.nodes(sol.x)
            print("found", N)
            if args.out:
                os.makedirs(args.out, exist_ok=True)
                with open(os.path.join(args.out, "disk_%d_%d_%d.json" % (n, k, N)), "w") as fh:
                    json.dump({"degree": n, "k": k, "points": N, "structure": st, "nodes": X, "weights": W}, fh)
            return


if __name__ == "__main__":
    main()


def export_rule(root, found, command):
    """Write a found rule (dict of main(): degree, k, nodes, weights) as a rule file of the family minimal_pointcount_for_degree_n_PI."""
    from rule_io import dumps_rule
    n, N = found["degree"], len(found["weights"])
    rule = {"id": "CA-B2-%02d-%d-PI-MPC" % (n, N), "family": "minimal_pointcount_for_degree_n_PI", "domain": "disk", "dimension": 2,
            "degree": n, "points": N, "quality": "PI", "origin": "found",
            "method": "Symmetric orbit search on the unit disk (code/disk_search.py): group D_%d, deterministic ring start, bounded Levenberg-Marquardt on the invariant Zernike equations" % found["k"],
            "author": "Claude (AI-assisted)",
            "reproduce": {"script": "code/disk_search.py", "seed": None, "command": command},
            "status": "proposed", "nodes": [[float(repr(float(v))) for v in p] for p in found["nodes"]],
            "weights": [float(w) for w in found["weights"]]}
    from rule_paths import domain_directory
    d = str(domain_directory(os.path.join(root, "rules"), rule["family"], "disk"))
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, rule["id"] + ".json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps_rule(rule).rstrip("\n") + "\n")
    return path


# ---------------------------------------------------------------- ring structures for high degrees


def ring_residual_jac(n, k, c, kinds, u):
    """Residual and Jacobian of the rule with centre weight (if c) and rings on the axes: u = [w_c], then (w, r) per ring.
    kinds[i] = 0 for a ring on the positive x axis, 1 for a ring at the angle pi / k."""
    rows = rows_of(n, k)
    if ring_rows_fast is not None:
        return ring_rows(rows,k,c,kinds,u)
    R = len(kinds)
    wc = u[:c]
    W = u[c:c + 2 * R:2]
    r = u[c + 1:c + 2 * R:2]
    sgn = np.array([1 if kd == 0 else -1 for kd in kinds])
    F = np.zeros(len(rows))
    J = np.zeros((len(rows), len(u)))
    for i, (l, m) in enumerate(rows):
        val, dval = radial(l, m, r, deriv=True)
        s = sgn ** (m // k)
        if c:
            c0 = 1.0 if l == 0 else (float(radial(l, m, np.array(0.0))) if m == 0 else 0.0)
            F[i] += wc[0] * c0
            J[i, 0] = c0
        F[i] += float((k * W * s * val).sum()) - (math.pi if l == 0 else 0.0)
        J[i, c:c + 2 * R:2] = k * s * val
        J[i, c + 1:c + 2 * R:2] = k * W * s * dval
    return F, J


def solve_rings(n, k, c, kinds, max_nfev=300, start=None):
    R = len(kinds)
    N = c + k * R
    radii = [math.sqrt((i + 0.5) / (R + (0.5 if c else 0.0) + 0.5)) for i in range(R)]
    u0 = np.array(([math.pi / N] if c else []) + [v for i in range(R) for v in (math.pi / N * k, radii[i])])
    if start is not None:
        u0 = np.asarray(start, dtype=float)
    lo = np.array(([1e-9] if c else []) + [1e-9, 0.0] * R)
    hi = np.array(([np.inf] if c else []) + [np.inf, 1.0] * R)
    sol = least_squares(lambda u: ring_residual_jac(n, k, c, kinds, u)[0], u0, jac=lambda u: ring_residual_jac(n, k, c, kinds, u)[1],
                        bounds=(lo, hi), method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=max_nfev)
    return sol


PI_LD = np.arccos(np.longdouble(-1))


def ring_nodes(k, c, kinds, u):
    X, W = ([[0.0, 0.0]], [u[0]]) if c else ([], [])
    R = len(kinds)
    for i, kd in enumerate(kinds):
        w, r = u[c + 2 * i], u[c + 2 * i + 1]
        for j in range(k):
            # angle (2 j + kd) pi / k in extended precision, so that the nodes are symmetric to rounding of the coordinates
            t = (2 * j + kd) * PI_LD / k
            X.append([float(np.longdouble(r) * np.cos(t)), float(np.longdouble(r) * np.sin(t))])
            W.append(w)
    return X, W


def resample_start(c, u_old, R_old, k_old, R_new, k_new):
    """Start of a ring rule with R_new rings from a solved rule with R_old rings: radii and weight densities interpolated
    over the ring index (rings sorted by radius), weights scaled with k_old / k_new."""
    W = np.array(u_old[c:c + 2 * R_old:2])
    r = np.array(u_old[c + 1:c + 2 * R_old:2])
    o = np.argsort(r)
    r, W = r[o], W[o]
    t_old = (np.arange(R_old) + 0.5) / R_old
    t_new = (np.arange(R_new) + 0.5) / R_new
    rn = np.interp(t_new, t_old, r)
    wn = np.interp(t_new, t_old, W) * k_old / k_new * R_old / R_new
    u = ([u_old[0]] if c else [])
    for i in range(R_new):
        u += [wn[i], rn[i]]
    return np.array(u)
