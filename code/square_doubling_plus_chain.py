"""Nested D4 square rules: each step doubles the node count and adds just enough extra nodes for the next target degree.

Start: atlas rule of degree 3 with 4 nodes. For each target degree the old nodes stay (weights free), as many
new nodes as there are old ones are added plus extra nodes (D4 orbits of 4 or 8 nodes, one orbit more per
failed attempt) until the system has a solution with positive weights. New orbits are placed by the
farthest-point rule of square_doubling_chain.py. Deterministic.

  python code/square_doubling_plus_chain.py --targets 3 5 7 11 15 23 31 47 --out chain.json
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
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--wmin", type=float, default=1e-8)
    ap.add_argument("--max-extra", type=int, default=100, help="largest extra number of nodes tried per step")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a = 1.0 / math.sqrt(3.0)
    fixed = np.array([[a, a]])
    kinds = ["diag"]
    log = [{"N": 4, "degree": 3, "extra": 0, "nodes": [[sx * a, sy * a, 1.0] for sx in (1, -1) for sy in (1, -1)]}]
    for target in args.targets[1:]:
        n_old = sum(SIZE[k] for k in kinds)
        existing = np.array(pl.expand(kinds, [tuple(f) for f in fixed]))
        found = None
        extra = 0
        while extra <= args.max_extra:
            reps = dc.place_orbits(existing, n_old + extra)
            params = len(kinds) + sum(1 if r[0] != "gen" else 2 for r in reps) + len(reps)
            if len(c4.basis_pairs(target)) <= params:
                out = pl.solve(fixed, kinds, reps, target, maxit=args.maxit)
                if out is not None:
                    print(f"target {target}, N={n_old + sum(SIZE[r[0]] for r in reps)}: residual {out[0]:.1e}, wmin {out[1]:.1e}", flush=True)
                    if out[0] < args.tol and out[1] > args.wmin:
                        found = (reps, out)
                        break
            extra += 4
        if found is None:
            print(f"target {target}: not reached with up to {args.max_extra} extra nodes")
            break
        reps, (r, wmin, wf, wn, p, q, z) = found
        allkinds = kinds + [rr[0] for rr in reps]
        pos = [tuple(f) for f in fixed] + [(p[k], q[k]) for k in range(len(reps))]
        weights = list(wf) + list(wn)
        nodes = []
        for kind, pq, w in zip(allkinds, pos, weights):
            for x, y in pl.expand([kind], [pq]):
                nodes.append([x, y, w])
        print(f"==> degree {target}: N={len(nodes)} (old {n_old}, doubled {2 * n_old}, extra {len(nodes) - 2 * n_old}), min weight {wmin:.2e}", flush=True)
        log.append({"N": len(nodes), "degree": target, "extra": len(nodes) - 2 * n_old, "wmin": float(wmin), "nodes": nodes})
        fixed = np.array(pos)
        kinds = allkinds
        if args.out:
            json.dump(log, open(args.out, "w"))


if __name__ == "__main__":
    main()
