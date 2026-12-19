"""Triangle: remove the C3 orbit whose weight is smallest relative to the local node density, then solve again.

Usage:
    python code/triangle_ratio_elim.py <rule.json> --degree N [--first 0] [--count 8] [--part 0 --parts 4] [--out DIR]

The stored rule (D3 is converted to C3; Cartesian nodes of the triangle (0,0), (1,0), (0,1)) is split into orbits
(code/triangle_orbit_elim.py).  The reference weight of a node with barycentric coordinates l is
    w_theo = W sqrt(l0 l1 l2) / sum_j sqrt(l0j l1j l2j)
(W: sum of all weights), so w / w_theo is about 1 in the regular part of a rule and small for a node that is
"too light" for its place, a natural candidate for removal.  The orbits are sorted by w / w_theo (smallest first);
orbits [first, first + count) are tried, in this process only every parts-th of them (offset part).
Orbits that would leave fewer nodes than equations are skipped.  Each try removes the orbit, gives the weight of its node to the 6 nearest nodes in proportion to 1 / distance, and solves the moment equations
with Levenberg-Marquardt (simplex_cubature.solve_lm); if that fails, the weight of the orbit is driven to zero along the
solution manifold (simplex_cubature.manifold_walk).  The list of ratios and the residual of every try go to
DIR/summary.txt; a solution with fewer nodes is checked with the full orthonormal basis (floating-point check)
and written as DIR/ratio_elim_d<degree>_n<N>.json (atlas rule format, with command).
Needs numpy and scipy.  Deterministic: no random numbers.
"""

# Imports.
import argparse
import os
import sys
import time

import numpy as np

# Program directory.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simplex_cubature as SC
import triangle_orbit_elim as TE
from rule_io import dumps_rule


def orbit_ratios(rule):
    """w / w_theo of every orbit (taken at the first node of the orbit)."""
    pts, wts = rule.expand()
    pts = np.array(pts)
    wts = np.array(wts)
    dens = np.sqrt(np.prod(pts, axis=1))
    wtheo = wts.sum() * dens / dens.sum()
    ratio = wts / np.maximum(wtheo, 1e-300)
    out = []
    start = 0
    for size in rule.sizes():
        out.append(float(ratio[start]))
        start += int(size)
    return np.array(out)


def without_orbit(rule, k, neighbours=6):
    """Rule without orbit k.

    neighbours = 0: the weights of all other orbits are scaled up so that the total mass stays.
    neighbours > 0: the weight of a node of orbit k is given to its nearest nodes, in proportion to 1 / distance
    (barycentric distance); every neighbour adds its share to the weight of its orbit, so the symmetry stays.
    """
    mults = [m for j, m in enumerate(rule.mults) if j != k]
    svals = [rule.s[j].copy() for j in range(len(rule.mults)) if j != k]
    sizes = rule.sizes()
    if neighbours <= 0:
        mass = sizes * rule.v ** 2
        scale = np.sqrt(mass.sum() / (mass.sum() - mass[k]))
        vvals = [rule.v[j] * scale for j in range(len(rule.mults)) if j != k]
    else:
        pts, wts = rule.expand()
        pts = np.array(pts)
        wts = np.array(wts)
        offs = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        orbit_of = np.zeros(len(wts), dtype=int)
        for j in range(len(sizes)):
            orbit_of[offs[j]:offs[j + 1]] = j
        node = offs[k]
        d = np.linalg.norm(pts - pts[node], axis=1)
        d[orbit_of == k] = np.inf
        near = np.argsort(d)[:neighbours]
        share = 1.0 / np.maximum(d[near], 1e-12)
        share = share / share.sum()
        # Weight per node of orbit j in the units of expand(): wts at its first node.
        wnode = np.array([wts[offs[j]] for j in range(len(sizes))])
        v2 = rule.v ** 2
        unit = wnode / np.maximum(v2, 1e-300)
        add = np.zeros(len(sizes))
        for i, sh in zip(near, share):
            add[orbit_of[i]] += sh * wts[node]
        newv2 = v2 + add / np.maximum(unit, 1e-300)
        vvals = [float(np.sqrt(newv2[j])) for j in range(len(rule.mults)) if j != k]
    out = SC.Rule(2, rule.group, mults, svals, vvals)
    out.normalise()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start")
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    command = "python code/triangle_ratio_elim.py " + " ".join(sys.argv[1:])
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    L, W, meta = TE.load_atlas(args.start)
    if TE.is_symmetric(L, W, SC.group_permutations(2, "S"), 1e-9):
        group = "S"
    elif TE.is_symmetric(L, W, SC.group_permutations(2, "A"), 1e-9):
        group = "A"
    else:
        sys.exit("start rule is neither D3 nor C3 symmetric")
    rule = TE.split_orbits(L, W, group)
    if group == "S":
        # A D3 rule is also a C3 rule; every orbit splits into two chiral ones.
        rule = SC.to_group(rule, "A")
        group = "A"
    rule = TE.split_edge_orbits(rule, 1e-6)
    n = args.degree
    pkd = SC.PKDBasis(2, n)
    ver = SC.Verifier(2, n, pkd)
    basis = SC.InvariantBasis(2, n, group, pkd)
    ok, rule, nr = SC.solve_lm(basis, rule, maxit=500)
    print("[%.0fs] start %d nodes, %d orbits, residual %.2e, ok=%s" % (time.time() - t0, rule.npoints(), len(rule.mults), nr, ok), flush=True)
    ratio = orbit_ratios(rule)
    sizes = rule.sizes()
    order = np.argsort(ratio)
    reps = rule.reps()
    lines = []
    for r, k in enumerate(order[:max(args.first + args.count, 20)]):
        lines.append("rank %d orbit %d size %d ratio %.4f rep %s" % (r, k, sizes[k], ratio[k], np.round(reps[k], 5).tolist()))
    with open(os.path.join(args.out, "ratios.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    for r in range(args.first, args.first + args.count):
        if r % args.parts != args.part:
            continue
        k = int(order[r])
        trial = without_orbit(rule, k)
        if trial.npoints() < basis.size:
            # Fewer nodes than equations of the C3 system: no solution can exist.
            msg = "rank %d orbit %d size %d ratio %.4f -> %d nodes below the %d equations, skipped" % (r, k, sizes[k], ratio[k], trial.npoints(), basis.size)
            print(msg, flush=True)
            with open(os.path.join(args.out, "summary.txt"), "a") as f:
                f.write(msg + "\n")
            continue
        ok, sol, nr = SC.solve_lm(basis, trial, maxit=500)
        nr_lm = nr
        if not ok:
            # Fallback: walk along the solution manifold while the orbit weight is driven to zero.
            ok, sol = SC.manifold_walk(basis, rule, ("remove", k, None))
            if ok:
                sol = SC.canonicalise(sol)
                ok, sol, nr = SC.solve_lm(basis, sol)
            else:
                nr = nr_lm
            if ok and sol.npoints() >= rule.npoints():
                ok = False
        msg = "rank %d orbit %d size %d ratio %.4f -> %d nodes, residual %.2e, ok=%s, %.0fs" % (r, k, sizes[k], ratio[k], sol.npoints() if ok else trial.npoints(), nr, ok, time.time() - t0)
        print(msg, flush=True)
        with open(os.path.join(args.out, "summary.txt"), "a") as f:
            f.write(msg + "\n")
        if ok:
            pts, wts = sol.expand()
            err = ver.error(pts, wts)
            if err < 1e-11 and float(pts.min()) >= -1e-14 and float(wts.min()) > 0.0:
                X, Wc = TE.to_atlas(sol)
                data = {"degree": n, "points": len(Wc), "symmetry": "chiral", "start": meta.get("id", ""), "max_moment_error": err,
                        "min_barycentric": float(pts.min()), "min_weight": float(Wc.min()),
                        "reproduce": {"script": "code/triangle_ratio_elim.py", "seed": None, "command": command},
                        "nodes": [[float(a), float(b)] for a, b in X], "weights": [float(w) for w in Wc]}
                path = os.path.join(args.out, "ratio_elim_d%d_n%d.json" % (n, len(Wc)))
                with open(path, "w") as f:
                    f.write(dumps_rule(data))
                print("saved", path, flush=True)


if __name__ == "__main__":
    main()
