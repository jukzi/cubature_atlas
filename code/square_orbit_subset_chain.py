"""High-degree atlas rule, orbit by orbit: start with the centre, add the orbit that helps most, adapt only the weights.

Positions stay those of the atlas rule. In each step every remaining orbit is tried; the one that gives
the highest degree with non-negative weights (NNLS on the D4 invariant moments) is added, ties are broken by
the smallest residual of the next higher degree. The result is a nested chain of sub-rules of the atlas rule.
Deterministic.

  python code/square_orbit_subset_chain.py --degree 47 --out subset.json
"""
import argparse
import glob
import json

import numpy as np
from scipy.optimize import nnls

import square_chain_elim as sce
import square_nested_d4_chain as c4

ORBIT_SIZE = {"gen": 8, "axis": 4, "diag": 4, "centre": 1}


def column(kind, p, q, pairs, dmax):
    """Invariant moment column of one orbit for all (a, b) in pairs."""
    P = c4.legendre_orthonormal(dmax, np.array([p, q]))
    f = c4.factor(kind)
    return np.array([f * (P[a][0] * P[b][1] + P[a][1] * P[b][0]) for a, b in pairs])


def solve_degree(cols, pairs, d):
    idx = [i for i, (a, b) in enumerate(pairs) if a + b <= d]
    A = np.column_stack([c[idx] for c in cols])
    t = np.zeros(len(idx))
    t[idx.index(pairs.index((0, 0)))] = 2.0 if False else 0.0
    t = np.array([2.0 if pairs[i] == (0, 0) else 0.0 for i in idx])
    w, r = nnls(A, t, maxiter=20000)
    return w, r


def max_degree(cols, pairs, dtop):
    best = 0
    for d in range(2, dtop + 1, 2):
        w, r = solve_degree(cols, pairs, d)
        if r < 1e-9:
            best = d
        else:
            break
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--degree", type=int, default=47)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rules = [json.load(open(f)) for f in glob.glob("../rules/minimal_fully_symmetric/square/*.json")
             + glob.glob("rules/minimal_fully_symmetric/square/*.json")]
    r = min((x for x in rules if x["degree"] == args.degree and x.get("quality") == "PI"), key=lambda x: x["points"])
    kinds, pos = sce.orbits_from_nodes(np.array(r["nodes"])[:, :2])
    dtop = args.degree - 1 if args.degree % 2 else args.degree
    pairs = c4.basis_pairs(dtop)
    cols = [column(k, p, q, pairs, dtop) for k, (p, q) in zip(kinds, pos)]
    if "centre" not in kinds:
        kinds, pos = kinds + ["centre"], np.vstack([pos, [0.0, 0.0]])
        cols.append(column("centre", 0.0, 0.0, pairs, dtop))
        print("Regel hat kein Zentrum, Zentrum wird zusätzlich genommen")
    chosen = [kinds.index("centre")]
    remaining = [i for i in range(len(kinds)) if i not in chosen]
    path = []
    while remaining:
        best = None
        for i in remaining:
            c = [cols[j] for j in chosen + [i]]
            d = max_degree(c, pairs, dtop)
            _, res = solve_degree(c, pairs, min(dtop, d + 2))
            key = (d, -res)
            if best is None or key > best[0]:
                best = (key, i)
        chosen.append(best[1])
        remaining.remove(best[1])
        n = sum(ORBIT_SIZE[kinds[j]] for j in chosen)
        deg = best[0][0] + 1
        path.append({"orbits": len(chosen), "N": n, "degree": deg if best[0][0] < dtop else args.degree})
        print(path[-1], flush=True)
    if args.out:
        json.dump({"base_degree": args.degree, "base_N": r["points"], "path": path,
                   "order": [[kinds[j], float(pos[j][0]), float(pos[j][1])] for j in chosen]}, open(args.out, "w"))


if __name__ == "__main__":
    main()
