"""triangle_orbit_swap: C3 symmetric triangle rule with N - 2 nodes from a stored C3 PI rule with N = 0 modulo 3 nodes (no centre node).
One generic C3 orbit (3 nodes) is removed and the centre node is added with the weight of the removed nodes, so only 3 - 1 = 2 nodes are lost.
The reduced C3 system has Z equations (Z = ceil(M / 3)) and N - 2 unknowns, so a start is promising for N - 2 >= Z.
The orbit to remove is taken in the order of --order (ratio: smallest w / w_theo first, w_theo = W sqrt(l0 l1 l2) / sum over all nodes of sqrt(l0 l1 l2); weight: smallest weight first; all orbits are tried up to --max-orbits).
The other orbits keep their nodes (no noise, deterministic); then Levenberg-Marquardt on the C3 reduced system (code/shell_c3_search.py, `lm`).
A solution (residual below 1e-12) is written with all digits to <out>/solution_<deg>_<N-2>_PI.json (or _PO when a node is outside; the search goes on then) (with command); every try is appended to <out>/summary.txt.
A solution may have nodes outside of the triangle or non-positive weights (weights are w = v^2, so they are positive); the file says whether all nodes are inside.
Usage: python code/triangle_orbit_swap.py --rule rules/minimal_pointcount_for_degree_n_PI/triangle/CA-T2-57-573-PI-MPC.json --out swap_out [--order ratio] [--max-orbits 20] [--steps 400]
Needs numpy and scipy (code/cubature_atlas.py, code/shell_c3_search.py)."""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubature_atlas as C
import shell_c3_search as SC
from rule_io import unpack_rule


def c3_orbits(X, W, tol=1e-9):
    """list of (representative, weight, node indices) of the generic C3 orbits of a C3 symmetric rule; ValueError if there is a centre node or the rule is not C3 symmetric"""
    n = len(X)
    used = np.zeros(n, dtype=bool)
    out = []
    for i in range(n):
        if used[i]:
            continue
        a = SC.ROT_A[0] @ X[i] + SC.ROT_A[1]
        b = SC.ROT_B[0] @ X[i] + SC.ROT_B[1]
        j = int(np.linalg.norm(X - a, axis=1).argmin())
        k = int(np.linalg.norm(X - b, axis=1).argmin())
        if np.linalg.norm(X[j] - a) > tol or np.linalg.norm(X[k] - b) > tol or len({i, j, k}) < 3:
            raise ValueError("not a C3 rule with generic orbits only (node %d)" % i)
        used[[i, j, k]] = True
        out.append((X[i].copy(), float(W[[i, j, k]].mean()), [i, j, k]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", required=True)
    ap.add_argument("--out", default="swap_out")
    ap.add_argument("--order", default="ratio", choices=["ratio", "weight"])
    ap.add_argument("--max-orbits", type=int, default=20)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--win", type=int, default=15)
    ap.add_argument("--gain", type=float, default=0.05)
    ap.add_argument("--dq", type=float, default=1e-4)
    ap.add_argument("--start", type=int, default=0, help="first candidate index (for splitting)")
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    rule = unpack_rule(json.load(open(a.rule)))
    n = rule["degree"]
    X = np.array(rule["nodes"], float)
    W = np.array(rule["weights"], float)
    B = C.Basis("triangle", n)
    orbs = c3_orbits(X, W)
    L = np.c_[1 - X.sum(1), X]
    s = np.sqrt(np.clip(L[:, 0] * L[:, 1] * L[:, 2], 0, None))
    wtheo = W.sum() * s / s.sum()
    ratio = np.array([np.mean(W[o[2]] / wtheo[o[2]]) for o in orbs])
    key = ratio if a.order == "ratio" else np.array([o[1] for o in orbs])
    order = np.argsort(key)
    os.makedirs(a.out, exist_ok=True)
    cmd = " ".join(sys.argv)
    Z = (((n + 1) * (n + 2) // 2) + 2) // 3
    print("degree %d N %d Z %d orbits %d" % (n, len(X), Z, len(orbs)), flush=True)
    for rank in list(range(len(order)))[a.start:a.max_orbits:a.stride]:
        drop = int(order[rank])
        keep = [o for j, o in enumerate(orbs) if j != drop]
        orbits = [("g3", [o[0][0], o[0][1]]) for o in keep] + [("ce", [])]
        weights = [o[1] for o in keep] + [3 * orbs[drop][1]]
        red = SC.Reduced(orbits)
        q = red.q_from(np.array(weights))
        t0 = time.time()
        q, res, used, why = SC.lm(B, red, q, a.steps, a.win, a.gain, a.dq, target=1e-13)
        Xn, Wn = red.nodes_weights(q)
        L = np.c_[1 - Xn.sum(1), Xn]
        inside = bool(L.min() >= 0)
        line = "deg %d N-2=%d rank %d (ratio %.3f) residual %.3e steps %d %s inside %s time %.0fs" % (n, len(Xn), rank, ratio[drop], res, used, why, inside, time.time() - t0)
        print(line, flush=True)
        with open(os.path.join(a.out, "summary.txt"), "a") as f:
            f.write(line + " | " + cmd + "\n")
        if res < 1e-12:
            sol = {"degree": n, "points": len(Xn), "rule": os.path.basename(a.rule), "removed_orbit": drop, "all_inside": inside, "residual": res, "command": cmd,
                   "nodes": [[float(x[0]), float(x[1]), float(w)] for x, w in zip(Xn, Wn)]}
            json.dump(sol, open(os.path.join(a.out, "solution_%d_%d_%s.json" % (n, len(Xn), "PI" if inside else "PO")), "w"))
            if inside:
                break


if __name__ == "__main__":
    main()
