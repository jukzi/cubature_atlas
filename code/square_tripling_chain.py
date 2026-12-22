"""Nested D4 square chain: the node count triples in every stage, then orbits are removed.

Start: a stored stage (e.g. degree 11 with 29 nodes from square_chain_elim.py). Each stage keeps
the old nodes (weights free), adds 2*N_old nodes as D4 orbits at farthest points in angle space,
searches the highest degree the moment system allows, then removes orbits with
minimal_sym_elim (old orbits frozen, moves all, reinsertion of outer orbits) at that degree.
The reduced rule is the start of the next stage. Deterministic.

  python code/square_tripling_chain.py --resume ce.json --steps 3 --out tripling.json
"""
import argparse
import json

import numpy as np

import minimal_sym_elim as me
import square_chain_elim as sce
import square_doubling_chain as dc
import square_nested_d4_chain as c4
import square_patterson_like_chain as pl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resume", required=True)
    ap.add_argument("--from-degree", type=int, default=11)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--factor", type=int, default=3)
    ap.add_argument("--time-limit", type=float, default=900.0)
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--wmin", type=float, default=1e-8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    log = [s for s in json.load(open(args.resume)) if s["degree"] <= args.from_degree]
    last = np.array(log[-1]["nodes"])[:, :2]
    kinds, fixed = sce.orbits_from_nodes(last)
    out_log = list(log)
    for step in range(args.steps):
        old_nodes = np.array(pl.expand(kinds, [tuple(f) for f in fixed]))
        n_old = len(old_nodes)
        reps = dc.place_orbits(old_nodes, (args.factor - 1) * n_old)
        n_start = n_old + sum(pl.ORBIT_SIZE[r[0]] for r in reps)
        params = len(kinds) + sum(1 if r[0] != "gen" else 2 for r in reps) + len(reps)
        deg = 1
        while len(c4.basis_pairs(deg + 1)) <= params:
            deg += 1
        found = None
        while deg > 0:
            out = pl.solve(fixed, kinds, reps, deg, maxit=args.maxit)
            if out is not None:
                print(f"N={n_start} deg={deg}: residual {out[0]:.1e}, wmin {out[1]:.1e}", flush=True)
                if out[0] < args.tol and out[1] > args.wmin:
                    found = (deg, out)
                    break
            deg -= 1
        if found is None:
            print(f"N={n_start}: no degree found")
            break
        deg, (r, wmin, wf, wn, p, q, z) = found
        allk = kinds + [rr[0] for rr in reps]
        pos = [tuple(f) for f in fixed] + [(p[k], q[k]) for k in range(len(reps))]
        w = list(wf) + list(wn)
        nodes, weights = [], []
        for kind, pq, ww in zip(allk, pos, w):
            for x, y in pl.expand([kind], [pq]):
                nodes.append((x, y))
                weights.append(ww)
        nodes, weights = np.array(nodes), np.array(weights)
        print(f"stage {step + 1}: {n_old} -> {len(nodes)} nodes, degree {deg}; removing orbits", flush=True)
        history, best, hit = me.eliminate_orbits(
            "square", deg, nodes, weights, order="efficiency", moves="all", seed=0, reinsert_outer=3,
            time_limit=args.time_limit, verbose=False, frozen_nodes=old_nodes)
        if best is not None:
            nodes, weights = np.asarray(best["nodes"]), np.asarray(best["weights"])
        keep = all(np.min(np.linalg.norm(nodes - o[None, :], axis=1)) < 1e-9 for o in old_nodes)
        print(f"==> degree {deg}: {n_old} -> {len(nodes)} nodes (start {n_start}), old kept {keep}", flush=True)
        out_log.append({"degree": deg, "N": int(len(nodes)), "N_before_removal": int(n_start), "old_kept": bool(keep),
                        "nodes": np.column_stack([nodes, weights]).tolist()})
        kinds, fixed = sce.orbits_from_nodes(nodes)
        if args.out:
            json.dump(out_log, open(args.out, "w"))


if __name__ == "__main__":
    main()
