"""Minimal nested D4 square rules with the degrees of the Patterson sequence 1, 5, 11, 23, 47, 95.

Each rule contains all nodes of the previous one (their positions stay, their weights are free).
For a target degree the new nodes start as all D4 orbits of a nested angle lattice (rows R = 2^k - 1,
the smallest lattice that solves the degree), the system is solved, and then orbits are removed
one by one, the smallest weight first, as long as the system stays solvable with positive weights.
Everything is deterministic.

  python code/square_patterson_like_chain.py --degrees 1 5 11 23 47 --out chain.json
"""
import argparse
import json
import math

import numpy as np
from scipy.optimize import least_squares

import square_nested_d4_chain as c4

ORBIT_SIZE = {"gen": 8, "axis": 4, "diag": 4, "centre": 1}


def solve(fixed, fixed_kinds, reps, deg, start=None, maxit=300):
    """Solve the D4 moment system; reps = list of [kind, pos...]. Returns None or (res, wmin, wf, wn, p, q)."""
    newkinds = [r[0] for r in reps]
    res, unpack, jac = c4.residual_fn(fixed, newkinds, fixed_kinds, deg)
    nf = len(fixed)
    nn = len(reps)
    wsum = sum(c4.factor(k) for k in list(fixed_kinds) + newkinds)
    z0 = [4.0 / wsum] * (nf + nn)
    lo = [0.0] * (nf + nn)
    hi = [np.inf] * (nf + nn)
    for r in reps:
        if r[0] == "gen":
            z0 += [r[2], r[3]]
            lo += [0.0, 0.0]
            hi += [0.9999, 0.9999]
        elif r[0] in ("axis", "diag"):
            z0 += [r[2]]
            lo += [0.0]
            hi += [0.9999]
    if start is not None:
        z0 = list(start)
    if len(z0) < len(c4.basis_pairs(deg)):
        return None
    sol = least_squares(res, np.array(z0), jac=jac, bounds=(lo, hi), method="trf", x_scale="jac",
                        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=maxit)
    wf, wn, p, q = unpack(sol.x)
    wmin = min(list(wf) + list(wn)) if nf + nn else 0.0
    return np.linalg.norm(sol.fun), wmin, wf, wn, p, q, sol.x


def pack_start(wf, wn, reps, p, q):
    z = list(wf) + list(wn)
    for k, r in enumerate(reps):
        if r[0] == "gen":
            z += [p[k], q[k]]
        elif r[0] in ("axis", "diag"):
            z += [p[k]]
    return z


def node_count(fixed_kinds, reps):
    return sum(ORBIT_SIZE[k] for k in fixed_kinds) + sum(ORBIT_SIZE[r[0]] for r in reps)


def expand(kinds, pos):
    pts = {}
    for kind, (p, q) in zip(kinds, pos):
        if kind == "centre":
            cand = [(0.0, 0.0)]
        else:
            cand = [(s * a, t * b) for s in (1, -1) for t in (1, -1) for a, b in ((p, q), (q, p))]
        for x, y in cand:
            pts[(round(x, 12), round(y, 12))] = (x, y)
    return list(pts.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--degrees", type=int, nargs="+", default=[1, 5, 11, 23, 47])
    ap.add_argument("--wmin", type=float, default=1e-8)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--tries", type=int, default=6, help="orbits tried for removal before the step stops")
    ap.add_argument("--resume", default=None, help="chain file of an earlier run: continue after its last rule")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    fixed = np.array([[0.0, 0.0]])
    fixed_kinds = ["centre"]
    log = [{"degree": 1, "N": 1, "nodes": [[0.0, 0.0, 4.0]]}]
    if args.resume:
        log = json.load(open(args.resume))
        orbits = {}
        for x, y, w in log[-1]["nodes"]:
            a, b = sorted((abs(x), abs(y)), reverse=True)
            orbits[(round(a, 9), round(b, 9))] = (a, b)
        fixed_kinds = []
        pos = []
        for (ra, rb), (a, b) in sorted(orbits.items()):
            fixed_kinds.append("centre" if a == 0 else ("axis" if rb == 0 else ("diag" if abs(ra - rb) < 1e-9 else "gen")))
            pos.append((a, b))
        fixed = np.array(pos)
        args.degrees = [d for d in args.degrees if d > log[-1]["degree"]]
    for deg in args.degrees:
        if deg == 1:
            continue
        done = False
        for k in range(2, 8):
            R = 2 ** k - 1
            reps = c4.lattice_orbits(R)
            reps = [r for r in reps if r[0] != "centre"
                    and np.min(np.hypot(fixed[:, 0] - r[2], fixed[:, 1] - r[3])) > 0.3 * math.pi / (R + 1) * 0.5]
            out = solve(fixed, fixed_kinds, reps, deg, maxit=args.maxit)
            print(f"  degree {deg}, lattice R={R}: " + ("too few unknowns" if out is None else f"residual {out[0]:.1e}, wmin {out[1]:.1e}"), flush=True)
            if out and out[0] < args.tol and out[1] > args.wmin:
                done = True
                break
        if not done:
            print(f"degree {deg}: no start lattice solves it")
            break
        print(f"degree {deg}: lattice R={R} start, N={node_count(fixed_kinds, reps)} solved", flush=True)
        cur = out
        while True:
            _, _, wf, wn, p, q, z = cur
            order = sorted(range(len(reps)), key=lambda k: wn[k] * ORBIT_SIZE[reps[k][0]])
            success = False
            for k in order[:args.tries]:
                keep = [j for j in range(len(reps)) if j != k]
                reps2 = [reps[j] for j in keep]
                # warm start: previous positions
                reps2 = [[r[0], r[1], p[j], q[j]] for r, j in zip(reps2, keep)]
                wn2 = [wn[j] for j in keep]
                z2 = pack_start(wf, wn2, reps2, [p[j] for j in keep], [q[j] for j in keep])
                out = solve(fixed, fixed_kinds, reps2, deg, start=z2, maxit=args.maxit)
                if out and out[0] < args.tol and out[1] > args.wmin:
                    reps, cur, success = reps2, out, True
                    break
            if not success:
                break
        _, wmin, wf, wn, p, q, z = cur
        kinds = fixed_kinds + [r[0] for r in reps]
        pos = [tuple(f) for f in fixed] + [(p[k], q[k]) for k in range(len(reps))]
        weights = list(wf) + list(wn)
        nodes = []
        for kind, (a, b), w in zip(kinds, pos, weights):
            for x, y in expand([kind], [(a, b)]):
                nodes.append([x, y, w])
        print(f"==> degree {deg}: N={len(nodes)} ({len(reps)} new orbits), min weight {wmin:.2e}", flush=True)
        log.append({"degree": deg, "N": len(nodes), "wmin": float(wmin), "nodes": nodes})
        fixed = np.array(pos)
        fixed_kinds = kinds
        if args.out:
            json.dump(log, open(args.out, "w"))


if __name__ == "__main__":
    main()
