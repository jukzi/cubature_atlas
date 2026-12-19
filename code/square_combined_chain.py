"""Nested D4 square rules: add many nodes by the farthest-point rule, then thin out orbit by orbit.

For each target degree the old nodes stay (weights free). The new nodes start as 2 x (old node count)
nodes placed by square_doubling_chain.place_orbits; after the first solution orbits with the smallest
weight are removed one by one as long as the system stays solvable with positive weights
(square_patterson_like_chain.py does the same from lattice orbits). Deterministic.

  python code/square_combined_chain.py --targets 3 5 7 11 15 23 31 47 --out chain.json
"""
import argparse
import json
import math

import numpy as np

import square_doubling_chain as dc
import square_nested_d4_chain as c4
import square_patterson_like_chain as pl

SIZE = pl.ORBIT_SIZE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", type=int, nargs="+", default=[3, 5, 7, 11, 15, 23, 31, 47])
    ap.add_argument("--factor", type=float, default=2.0, help="new nodes at the start = factor x old nodes")
    ap.add_argument("--tries", type=int, default=6)
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--wmin", type=float, default=1e-8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a = 1.0 / math.sqrt(3.0)
    fixed = np.array([[a, a]])
    kinds = ["diag"]
    log = [{"N": 4, "degree": 3, "nodes": [[sx * a, sy * a, 1.0] for sx in (1, -1) for sy in (1, -1)]}]
    for target in args.targets[1:]:
        n_old = sum(SIZE[k] for k in kinds)
        existing = np.array(pl.expand(kinds, [tuple(f) for f in fixed]))
        factor = args.factor
        cur = None
        while cur is None and factor < 8:
            reps = dc.place_orbits(existing, int(factor * n_old))
            out = pl.solve(fixed, kinds, reps, target, maxit=args.maxit)
            if out is not None and out[0] < args.tol and out[1] > args.wmin:
                cur = out
            else:
                factor += 1.0
        if cur is None:
            print(f"target {target}: no start solves it")
            break
        print(f"target {target}: start with {int(factor * n_old)} new nodes solved", flush=True)
        while True:
            _, _, wf, wn, p, q, z = cur
            order = sorted(range(len(reps)), key=lambda k: wn[k] * SIZE[reps[k][0]])
            success = False
            for k in order[:args.tries]:
                keep = [j for j in range(len(reps)) if j != k]
                reps2 = [[reps[j][0], reps[j][1], p[j], q[j]] for j in keep]
                wn2 = [wn[j] for j in keep]
                z2 = pl.pack_start(wf, wn2, reps2, [p[j] for j in keep], [q[j] for j in keep])
                out = pl.solve(fixed, kinds, reps2, target, start=z2, maxit=args.maxit)
                if out and out[0] < args.tol and out[1] > args.wmin:
                    reps, cur, success = reps2, out, True
                    break
            if not success:
                break
        _, wmin, wf, wn, p, q, z = cur
        allkinds = kinds + [r[0] for r in reps]
        pos = [tuple(f) for f in fixed] + [(p[k], q[k]) for k in range(len(reps))]
        weights = list(wf) + list(wn)
        nodes = []
        for kind, pq, w in zip(allkinds, pos, weights):
            for x, y in pl.expand([kind], [pq]):
                nodes.append([x, y, w])
        print(f"==> degree {target}: N={len(nodes)} (old {n_old}, new {len(nodes) - n_old}), min weight {wmin:.2e}", flush=True)
        log.append({"N": len(nodes), "degree": target, "wmin": float(wmin), "nodes": nodes})
        fixed = np.array(pos)
        kinds = allkinds
        if args.out:
            json.dump(log, open(args.out, "w"))


if __name__ == "__main__":
    main()
