"""How many nodes must be added to a minimal fully symmetric atlas rule (nodes kept) to gain degree +2?

For each base degree the atlas rule (rules/minimal_fully_symmetric/square, PI) keeps its nodes (weights
free again, so old and new rule form an embedded pair). New D4 orbits are placed at farthest points in
angle space; the number of new nodes grows in steps until the moment system of degree d+gain has a
solution with positive weights. Then orbits are removed with minimal_sym_elim (old nodes frozen).
Deterministic.

  python code/square_add_for_estimator.py --degrees 7 11 15 23 --out add.json
"""
import argparse
import glob
import json

import numpy as np

import minimal_sym_elim as me
import square_chain_elim as sce
import square_doubling_chain as dc
import square_patterson_like_chain as pl


def atlas_rule(degree):
    best = None
    for f in glob.glob("rules/minimal_fully_symmetric/square/*.json"):
        r = json.load(open(f))
        if r.get("quality") == "PI" and r["degree"] == degree and (best is None or r["points"] < best["points"]):
            best = r
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--degrees", type=int, nargs="+", default=[7, 11, 15, 23, 31, 47])
    ap.add_argument("--gain", type=int, default=2)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--max-add", type=int, default=400)
    ap.add_argument("--time-limit", type=float, default=300.0)
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = []
    for d in args.degrees:
        r = atlas_rule(d)
        base = np.array(r["nodes"])[:, :2]
        kinds, fixed = sce.orbits_from_nodes(base)
        old = np.array(pl.expand(kinds, [tuple(f) for f in fixed]))
        target = d + args.gain
        found = None
        for m in range(args.step, args.max_add + 1, args.step):
            reps = dc.place_orbits(old, m)
            res = pl.solve(fixed, kinds, reps, target, maxit=args.maxit)
            if res and res[0] < 1e-12 and res[1] > 1e-8:
                found = (m, reps, res)
                break
        if found is None:
            print(f"degree {d} ({len(old)}): no solution up to +{args.max_add}", flush=True)
            continue
        m, reps, (rr, wmin, wf, wn, p, q, z) = found
        allk = kinds + [x[0] for x in reps]
        pos = [tuple(f) for f in fixed] + [(p[k], q[k]) for k in range(len(reps))]
        w = list(wf) + list(wn)
        nodes, weights = [], []
        for kind, pq, ww in zip(allk, pos, w):
            for x, y in pl.expand([kind], [pq]):
                nodes.append((x, y))
                weights.append(ww)
        nodes, weights = np.array(nodes), np.array(weights)
        n0 = len(nodes)
        hist, best, hit = me.eliminate_orbits("square", target, nodes, weights, order="efficiency", moves="all",
                                              seed=0, reinsert_outer=3, time_limit=args.time_limit,
                                              verbose=False, frozen_nodes=old)
        if best is not None:
            nodes, weights = np.asarray(best["nodes"]), np.asarray(best["weights"])
        keep = all(np.min(np.linalg.norm(nodes - o[None, :], axis=1)) < 1e-9 for o in old)
        print(f"degree {d}->{target}: {len(old)} nodes + {len(nodes) - len(old)} new = {len(nodes)} "
              f"(before removal +{n0 - len(old)}), old kept {keep}", flush=True)
        out.append({"degree": d, "target": target, "N_old": len(old), "N_new": int(len(nodes)),
                    "added": int(len(nodes) - len(old)), "added_before_removal": int(n0 - len(old)),
                    "old_kept": bool(keep), "nodes": np.column_stack([nodes, weights]).tolist()})
        if args.out:
            json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()
