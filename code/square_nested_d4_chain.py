"""Nested D4-symmetric square rules on the angle lattices R = 1, 3, 7, 15, 31, ... (Patterson-like).

Stage k has the lattice (i h, j h), h = pi/(R+1), i + j even, i, j = 1..R, R = 2^k - 1 (angles
theta = arccos(-x)). The nodes of the previous stage stay exactly where they are (only their
weights are free). The remaining lattice orbits (D4) are new nodes: their positions start on the
lattice and are solved together with all weights, for the highest degree that has a solution
with positive weights. Everything is deterministic (no random numbers).

  python code/square_nested_d4_chain.py --stages 5 --out results.json
"""
import argparse
import json
import math
import sys

import numpy as np
from numpy.polynomial import legendre as L
from scipy.optimize import least_squares


def lattice_orbits(R):
    """D4 orbit representatives (kind, p, q) of the lattice with R rows, in x coordinates, p >= q >= 0."""
    h = math.pi / (R + 1)
    c = (R + 1) // 2
    reps = []
    for u in range(0, c):
        for v in range(0, u + 1):
            if (u + v) % 2:
                continue
            x = -math.cos((c + u) * h)
            y = -math.cos((c + v) * h)
            kind = "centre" if u == 0 else ("axis" if v == 0 else ("diag" if u == v else "gen"))
            reps.append([kind, (u, v), x, y])
    return reps


def factor(kind):
    return {"gen": 4.0, "axis": 2.0, "diag": 2.0, "centre": 0.5}[kind]


def basis_pairs(deg):
    return [(a, b) for a in range(0, deg + 1, 2) for b in range(0, a + 1, 2) if a + b <= deg]


def legendre_orthonormal(n, x):
    out = np.empty((n + 1,) + np.shape(x))
    for k in range(n + 1):
        coef = np.zeros(k + 1)
        coef[k] = 1.0
        out[k] = math.sqrt((2 * k + 1) / 2) * L.legval(x, coef)
    return out


def legendre_orthonormal_derivative(n, x):
    out = np.empty((n + 1,) + np.shape(x))
    for k in range(n + 1):
        coef = np.zeros(k + 1)
        coef[k] = 1.0
        out[k] = math.sqrt((2 * k + 1) / 2) * L.legval(x, L.legder(coef)) if k > 0 else 0.0
    return out


def residual_fn(fixed, newkinds, fixed_kinds, deg):
    pairs = basis_pairs(deg)
    A = np.array([a for a, b in pairs])
    Bv = np.array([b for a, b in pairs])
    fk = np.array([factor(k) for k in fixed_kinds])
    nk = np.array([factor(k) for k in newkinds])
    target = np.zeros(len(pairs))
    target[0] = 2.0  # integral of P0 P0 over the square

    def moments(p, q, f):
        Pp = legendre_orthonormal(deg, p)
        Pq = legendre_orthonormal(deg, q)
        return f[None, :] * (Pp[A] * Pq[Bv] + Pq[A] * Pp[Bv])

    fixed_m = moments(fixed[:, 0], fixed[:, 1], fk) if len(fixed) else np.zeros((len(pairs), 0))

    def unpack(z):
        nf = len(fixed)
        nn = len(newkinds)
        wf = z[:nf]
        wn = z[nf:nf + nn]
        rest = z[nf + nn:]
        p = np.empty(nn)
        q = np.empty(nn)
        i = 0
        for k, kind in enumerate(newkinds):
            if kind == "gen":
                p[k], q[k] = rest[i], rest[i + 1]
                i += 2
            elif kind == "axis":
                p[k], q[k] = rest[i], 0.0
                i += 1
            elif kind == "diag":
                p[k], q[k] = rest[i], rest[i]
                i += 1
            else:
                p[k], q[k] = 0.0, 0.0
        return wf, wn, p, q

    def res(z):
        wf, wn, p, q = unpack(z)
        m = fixed_m @ wf
        if len(newkinds):
            m = m + moments(p, q, nk) @ wn
        return m - target

    def jac(z):
        wf, wn, p, q = unpack(z)
        nf = len(fixed)
        nn = len(newkinds)
        cols = [fixed_m, moments(p, q, nk) if nn else np.zeros((len(pairs), 0))]
        if nn:
            Pp = legendre_orthonormal(deg, p)
            Pq = legendre_orthonormal(deg, q)
            Dp = legendre_orthonormal_derivative(deg, p)
            Dq = legendre_orthonormal_derivative(deg, q)
            dp = nk[None, :] * wn[None, :] * (Dp[A] * Pq[Bv] + Pq[A] * Dp[Bv])
            dq = nk[None, :] * wn[None, :] * (Pp[A] * Dq[Bv] + Dq[A] * Pp[Bv])
            for k, kind in enumerate(newkinds):
                if kind == "gen":
                    cols.append(dp[:, k:k + 1])
                    cols.append(dq[:, k:k + 1])
                elif kind == "axis":
                    cols.append(dp[:, k:k + 1])
                elif kind == "diag":
                    cols.append(dp[:, k:k + 1] + dq[:, k:k + 1])
        return np.hstack(cols)

    return res, unpack, jac


def solve_stage(fixed, fixed_kinds, new_reps, deg, maxit=400):
    newkinds = [r[0] for r in new_reps]
    res, unpack, jac = residual_fn(fixed, newkinds, fixed_kinds, deg)
    nf = len(fixed)
    nn = len(new_reps)
    z0 = [0.0] * (nf + nn)
    lo = [0.0] * (nf + nn)
    hi = [np.inf] * (nf + nn)
    area = 4.0 / (2 * nf * 0 + sum(factor(k) for k in list(fixed_kinds) + newkinds))
    z0 = [area] * (nf + nn)
    for r in new_reps:
        if r[0] == "gen":
            z0 += [r[2], r[3]]
            lo += [0.0, 0.0]
            hi += [0.9999, 0.9999]
        elif r[0] in ("axis", "diag"):
            z0 += [r[2]]
            lo += [0.0]
            hi += [0.9999]
    npar = len(z0)
    ne = len(basis_pairs(deg))
    if npar < ne:
        return None, ne, npar
    sol = least_squares(res, np.array(z0), jac=jac, bounds=(lo, hi), method="trf", x_scale="jac",
                        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=maxit)
    r = np.linalg.norm(sol.fun)
    wf, wn, p, q = unpack(sol.x)
    wmin = min(list(wf) + list(wn)) if nf + nn else 0
    return (r, wmin, wf, wn, p, q), ne, npar


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", type=int, default=4, help="number of stages after the centre point (R = 3, 7, ...)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--maxdeg", type=int, default=200)
    ap.add_argument("--maxit", type=int, default=400, help="maximum residual evaluations per degree")
    ap.add_argument("--start-degree", type=int, default=None, help="first degree tried in the last stage")
    ap.add_argument("--resume", default=None, help="state file written by --state of an earlier run")
    ap.add_argument("--state", default=None, help="write the fixed orbits after every stage")
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--wmin", type=float, default=1e-8, help="smallest accepted weight")
    args = ap.parse_args()
    fixed = np.array([[0.0, 0.0]])
    fixed_kinds = ["centre"]
    log = [{"R": 1, "N": 1, "degree": 1, "nodes": [[0.0, 0.0, 4.0]]}]
    prev_R = 1
    first_stage = 1
    if args.resume:
        saved = json.load(open(args.resume))
        fixed = np.array(saved["fixed"])
        fixed_kinds = saved["kinds"]
        log = saved["log"]
        prev_R = log[-1]["R"]
        first_stage = int(math.log2(prev_R + 1))
    for stage in range(first_stage, args.stages + 1):
        R = 2 ** (stage + 1) - 1
        # orbits of the new lattice that are new (not on the old lattice positions)
        reps = lattice_orbits(R)
        new_reps = [r for r in reps if not (r[1][0] % 2 == 0 and r[1][1] % 2 == 0 and (r[1][0] // 2 + r[1][1] // 2) % 2 == 0)]
        n_old = sum(8 if k == "gen" else (1 if k == "centre" else 4) for k in fixed_kinds)
        N = n_old + sum(8 if r[0] == "gen" else (1 if r[0] == "centre" else 4) for r in new_reps)
        best = None
        top = min(args.maxdeg, 3 * R)
        if args.start_degree and stage == args.stages:
            top = min(top, args.start_degree)
        for deg in range(top, 0, -1):
            out, ne, npar = solve_stage(fixed, fixed_kinds, new_reps, deg, args.maxit)
            if out is None:
                continue
            r, wmin, wf, wn, p, q = out
            print(f"R={R} N={N} deg={deg}: eq={ne} unknowns={npar} residual={r:.1e} wmin={wmin:.2e}", flush=True)
            if r < args.tol and wmin > args.wmin:
                best = (deg, out)
                break
        if best is None:
            print(f"R={R}: no degree found")
            break
        deg, (r, wmin, wf, wn, p, q) = best
        nodes = []
        def add(kind, pp, qq, w):
            if kind == "gen":
                pts = {(s * a, t * b) for s in (1, -1) for t in (1, -1) for a, b in ((pp, qq), (qq, pp))}
            elif kind == "centre":
                pts = {(0.0, 0.0)}
            else:
                pts = {(s * a, t * b) for s in (1, -1) for t in (1, -1) for a, b in ((pp, qq), (qq, pp))}
            for x, y in pts:
                nodes.append([x, y, w])
        for k, kind in enumerate(fixed_kinds):
            add(kind, fixed[k, 0], fixed[k, 1], wf[k])
        for k, rep in enumerate(new_reps):
            add(rep[0], p[k], q[k], wn[k])
        # dedupe points that coincide (axis/diag orbits)
        seen = {}
        for x, y, w in nodes:
            seen[(round(x, 12), round(y, 12))] = [x, y, w]
        nodes = list(seen.values())
        log.append({"R": R, "N": len(nodes), "degree": deg, "wmin": float(wmin), "nodes": nodes})
        print(f"==> R={R}: N={len(nodes)}, degree {deg}, min weight {wmin:.2e}", flush=True)
        fixed = np.vstack([fixed, np.column_stack([p, q])])
        fixed_kinds = fixed_kinds + [rep[0] for rep in new_reps]
        prev_R = R
        if args.state:
            json.dump({"fixed": fixed.tolist(), "kinds": fixed_kinds, "log": log}, open(args.state, "w"))
        if args.out:
            json.dump(log, open(args.out, "w"))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(log, f)


if __name__ == "__main__":
    main()
