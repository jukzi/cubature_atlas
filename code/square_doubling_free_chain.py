"""Doubling chain 4, 8, 16, ... for nested square rules without symmetry.

Same idea as square_doubling_chain.py (start: atlas rule of degree 3 with 4 nodes, each step adds as
many new nodes as there are old ones, old nodes stay, all weights free), but no symmetry: the new nodes are
placed one by one at the point of the angle square farthest from all nodes placed so far (the boundary
reflects), then all new positions and all weights are solved. The degree is searched from the
counting limit (equations (d+1)(d+2)/2 <= unknowns) downwards. Deterministic.

  python code/square_doubling_free_chain.py --steps 6 --out chain_free.json
"""
import argparse
import json
import math

import numpy as np

import square_nested_free_chain as fc


def reflect(th):
    out = []
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            tx = th[:, 0] if dx == 0 else (-th[:, 0] if dx == 1 else 2 * math.pi - th[:, 0])
            ty = th[:, 1] if dy == 0 else (-th[:, 1] if dy == 1 else 2 * math.pi - th[:, 1])
            out.append(np.column_stack([tx, ty]))
    return np.vstack(out)


def place(existing_xy, count, grid=120):
    """Greedy farthest-point placement of `count` nodes in the angle square (boundary = mirror)."""
    ts = (np.arange(grid) + 0.5) * math.pi / grid
    cand = np.array([(t, s) for t in ts for s in ts])
    dist = np.full(len(cand), 1e9)
    pts = reflect(np.arccos(-np.array(existing_xy)))
    for q in pts:
        dist = np.minimum(dist, np.hypot(cand[:, 0] - q[0], cand[:, 1] - q[1]))
    new = []
    for _ in range(count):
        k = int(np.argmax(dist))
        t = cand[k]
        new.append(t)
        for q in reflect(t[None, :]):
            dist = np.minimum(dist, np.hypot(cand[:, 0] - q[0], cand[:, 1] - q[1]))
    return np.clip(-np.cos(np.array(new)), -0.9995, 0.9995)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--wmin", type=float, default=1e-8)
    ap.add_argument("--warm", default=None, help="chain file of square_doubling_chain.py: fixed nodes and starting positions come from it")
    ap.add_argument("--noise", type=float, default=0.01, help="noise on the starting positions of the new nodes (angle units of the node spacing)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a = 1.0 / math.sqrt(3.0)
    fixed = np.array([[sx * a, sy * a] for sx in (1, -1) for sy in (1, -1)])
    log = [{"N": 4, "degree": 3, "nodes": [[x, y, 1.0] for x, y in fixed]}]
    warm = json.load(open(args.warm)) if args.warm else None
    rng = np.random.default_rng(args.seed)
    for step in range(1, args.steps + 1):
        if warm:
            fixed = np.array(warm[step - 1]["nodes"])[:, :2]
            allp = np.array(warm[step]["nodes"])[:, :2]
            keep = [k for k in range(len(allp)) if np.min(np.hypot(*(fixed - allp[k]).T)) > 1e-9]
            th = np.arccos(-allp[keep])
            spacing = math.pi / math.sqrt(len(allp))
            th = np.clip(th + args.noise * spacing * rng.standard_normal(th.shape), 0.05, math.pi - 0.05)
            new_xy = -np.cos(th)
            wall = np.array(warm[step]["nodes"])[:, 2]
            old_idx = [int(np.argmin(np.hypot(*(allp - f).T))) for f in fixed]
            w0 = np.concatenate([wall[old_idx], wall[keep]])
        n_old = len(fixed)
        if not warm:
            new_xy = place(fixed, n_old)
        deg = 1
        while (deg + 2) * (deg + 3) // 2 <= n_old + 3 * n_old:
            deg += 1
        found = None
        while deg > 0:
            out = fc.solve_stage(fixed, new_xy, deg, args.maxit, w0 if warm else None)
            if out is not None:
                r, wmin, wf, wn, pos = out
                print(f"N={2 * n_old} deg={deg}: residual {r:.1e}, wmin {wmin:.1e}", flush=True)
                if r < args.tol and wmin > args.wmin:
                    found = (deg, wf, wn, pos, wmin)
                    break
            deg -= 1
        if found is None:
            print("no degree found")
            break
        deg, wf, wn, pos, wmin = found
        nodes = [[fixed[k, 0], fixed[k, 1], wf[k]] for k in range(n_old)] + [[pos[k, 0], pos[k, 1], wn[k]] for k in range(n_old)]
        print(f"==> N={2 * n_old}: degree {deg}, min weight {wmin:.2e}", flush=True)
        log.append({"N": 2 * n_old, "degree": deg, "wmin": float(wmin), "nodes": nodes})
        fixed = np.vstack([fixed, pos])
        if warm:
            fixed = None
        if args.out:
            json.dump(log, open(args.out, "w"))


if __name__ == "__main__":
    main()
