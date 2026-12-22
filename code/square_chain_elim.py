"""Nested D4 square chain whose orbit removal uses the reduction program of code/minimal_sym_elim.py.

Every stage starts as in square_patterson_like_chain.py: the orbits of the previous stage stay (frozen,
only their weights are unknowns), all orbits of the smallest nested angle lattice that solves the target
degree are added, the system is solved. Then minimal_sym_elim.eliminate_orbits removes orbits, demotes
orbits to smaller strata (fewer mirror images), swaps orbits for the centre and reinserts exterior orbits
in the interior ("teleport"), never touching the frozen orbits. Deterministic for a given --seed.

  python code/square_chain_elim.py --degrees 5 11 23 47 --time-limit 600 --out chain.json
"""
import argparse
import json
import math

import numpy as np

import minimal_sym_elim as me
import square_nested_d4_chain as c4
import square_patterson_like_chain as pl


def orbits_from_nodes(nodes):
    """Group nodes (x, y) into D4 orbits; returns (kinds, positions) with positions (p, q), p >= q >= 0."""
    found = {}
    for x, y in nodes:
        a, b = sorted((abs(x), abs(y)), reverse=True)
        found[(round(a, 9), round(b, 9))] = (a, b)
    kinds = []
    pos = []
    for (ra, rb), (a, b) in sorted(found.items()):
        kinds.append("centre" if ra == 0 else ("axis" if rb == 0 else ("diag" if abs(ra - rb) < 1e-9 else "gen")))
        pos.append((a, b))
    return kinds, np.array(pos)


def start_rule(fixed, kinds, deg, maxit, tol, wmin):
    for k in range(2, 8):
        R = 2 ** k - 1
        reps = c4.lattice_orbits(R)
        reps = [r for r in reps if r[0] != "centre"
                and np.min(np.hypot(fixed[:, 0] - r[2], fixed[:, 1] - r[3])) > 0.15 * math.pi / (R + 1)]
        out = pl.solve(fixed, kinds, reps, deg, maxit=maxit)
        if out and out[0] < tol and out[1] > wmin:
            _, _, wf, wn, p, q, z = out
            allk = kinds + [r[0] for r in reps]
            pos = [tuple(f) for f in fixed] + [(p[j], q[j]) for j in range(len(reps))]
            w = list(wf) + list(wn)
            nodes = []
            weights = []
            for kind, pq, ww in zip(allk, pos, w):
                for x, y in pl.expand([kind], [pq]):
                    nodes.append((x, y))
                    weights.append(ww)
            return R, np.array(nodes), np.array(weights)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--degrees", type=int, nargs="+", default=[5, 11, 23, 47])
    ap.add_argument("--time-limit", type=float, default=600.0, help="seconds per stage for the reduction")
    ap.add_argument("--reinsert-outer", type=int, default=3)
    ap.add_argument("--moves", choices=("delete", "all"), default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--wmin", type=float, default=1e-8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", default=None, help="log JSON of an earlier run; continue from its last stage")
    args = ap.parse_args()
    fixed = np.array([[0.0, 0.0]])
    kinds = ["centre"]
    log = [{"degree": 1, "N": 1, "nodes": [[0.0, 0.0, 4.0]]}]
    if args.resume:
        log = json.load(open(args.resume))
        last = np.array(log[-1]["nodes"])[:, :2]
        kinds, fixed = orbits_from_nodes(last)
    for deg in args.degrees:
        if deg <= 1:
            continue
        old_nodes = np.array(pl.expand(kinds, [tuple(f) for f in fixed]))
        st = start_rule(fixed, kinds, deg, args.maxit, args.tol, args.wmin)
        if st is None:
            print(f"degree {deg}: no start solves it")
            break
        R, nodes, weights = st
        print(f"degree {deg}: start lattice R={R}, {len(nodes)} nodes (old {len(old_nodes)})", flush=True)
        history, best, hit = me.eliminate_orbits(
            "square", deg, nodes, weights, order="efficiency", moves=args.moves, seed=args.seed,
            reinsert_outer=args.reinsert_outer, time_limit=args.time_limit, verbose=False,
            frozen_nodes=old_nodes,
        )
        if best is not None:
            nodes = np.asarray(best["nodes"])
            weights = np.asarray(best["weights"])
        kinds_new, pos = orbits_from_nodes(nodes)
        moves = {}
        for h in history:
            moves[h[0]] = moves.get(h[0], 0) + 1
        print(f"==> degree {deg}: N={len(nodes)} moves {moves}{' (time limit)' if hit else ''}", flush=True)
        # check that every old node survived unchanged
        keep = all(np.min(np.linalg.norm(nodes - o[None, :], axis=1)) < 1e-9 for o in old_nodes)
        print(f"    old nodes kept exactly: {keep}", flush=True)
        log.append({"degree": deg, "N": int(len(nodes)), "moves": moves, "old_kept": bool(keep),
                    "nodes": np.column_stack([nodes, weights]).tolist()})
        fixed = pos
        kinds = kinds_new
        if args.out:
            json.dump(log, open(args.out, "w"))


if __name__ == "__main__":
    main()
