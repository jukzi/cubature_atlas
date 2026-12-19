"""Square rules whose node count doubles in every step: 4, 8, 16, 32, ... (D4 symmetric, nested).

Start is the atlas rule of degree 3 with 4 nodes. In each step the old nodes stay (weights free)
and as many new nodes are added as there are old ones. The new nodes are D4 orbits placed one
after the other at the point of the angle square (theta = arccos(-x)) that is farthest from all
nodes placed so far (orbit kinds axis, diagonal and general are all tried at each position;
boundary and the symmetry mirror lines reflect). The highest degree is searched from the
counting limit downwards. Deterministic, no random numbers.

  python code/square_doubling_chain.py --steps 6 --out chain.json
"""
import argparse
import json
import math

import numpy as np

import square_nested_d4_chain as c4
import square_patterson_like_chain as pl

SIZE = pl.ORBIT_SIZE


def images(kind, p, q):
    return c4_expand(kind, p, q)


def c4_expand(kind, p, q):
    return pl.expand([kind], [(p, q)])


def angle_points(xy):
    xy = np.array(xy).reshape(-1, 2)
    return np.arccos(-xy)


def reflect(th):
    """Add the mirror images at the boundary of the angle square (reflection at 0 and pi)."""
    out = []
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            tx = th[:, 0] if dx == 0 else (-th[:, 0] if dx == 1 else 2 * math.pi - th[:, 0])
            ty = th[:, 1] if dy == 0 else (-th[:, 1] if dy == 1 else 2 * math.pi - th[:, 1])
            out.append(np.column_stack([tx, ty]))
    return np.vstack(out)


def place_orbits(existing_xy, nodes_needed, grid=160):
    """Greedy farthest-point placement of D4 orbits until nodes_needed new nodes are placed."""
    reps = []
    th = reflect(angle_points(existing_xy))
    ts = np.linspace(math.pi / 2, math.pi, grid + 1)[1:-1]
    placed = 0
    while placed < nodes_needed:
        best = None
        remaining = nodes_needed - placed
        cands = []
        for p in -np.cos(ts):
            cands.append(("axis", p, 0.0))
            cands.append(("diag", p, p))
        if remaining >= 8:
            for i, t in enumerate(ts[::2]):
                for s in ts[::2]:
                    if s < t - 1e-9:
                        cands.append(("gen", -math.cos(t), -math.cos(s)))
        # distance from each candidate to the set (all its images vs existing)
        for kind, p, q in cands:
            pts = angle_points(images(kind, p, q))
            d = np.min(np.hypot(pts[:, None, 0] - th[None, :, 0], pts[:, None, 1] - th[None, :, 1]))
            own = reflect(pts)
            dd = np.hypot(pts[:, None, 0] - own[None, :, 0], pts[:, None, 1] - own[None, :, 1])
            dd = dd[dd > 1e-9]
            if len(dd):
                d = min(d, dd.min())
            if best is None or d > best[0] + 1e-12:
                best = (d, kind, p, q)
        d, kind, p, q = best
        reps.append([kind, None, p, q])
        placed += SIZE[kind]
        th = np.vstack([th, reflect(angle_points(images(kind, p, q)))])
    return reps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--wmin", type=float, default=1e-8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a = 1.0 / math.sqrt(3.0)
    fixed = np.array([[a, a]])
    kinds = ["diag"]
    log = [{"N": 4, "degree": 3, "nodes": [[sx * a, sy * a, 1.0] for sx in (1, -1) for sy in (1, -1)]}]
    for step in range(1, args.steps + 1):
        n_old = sum(SIZE[k] for k in kinds)
        reps = place_orbits(pl.expand_nodes(kinds, fixed) if hasattr(pl, "expand_nodes") else
                            np.array(pl.expand(kinds, [tuple(f) for f in fixed])), n_old)
        params = len(kinds) + sum(1 if r[0] != "gen" else 2 for r in reps) + len(reps)
        deg = 1
        while len(c4.basis_pairs(deg + 1)) <= params:
            deg += 1
        found = None
        while deg > 0:
            out = pl.solve(fixed, kinds, reps, deg, maxit=args.maxit)
            if out is not None:
                print(f"N={2 * n_old} deg={deg}: residual {out[0]:.1e}, wmin {out[1]:.1e}", flush=True)
                if out[0] < args.tol and out[1] > args.wmin:
                    found = (deg, out)
                    break
            deg -= 1
        if found is None:
            print(f"N={2 * n_old}: no degree found")
            break
        deg, (r, wmin, wf, wn, p, q, z) = found
        allkinds = kinds + [rr[0] for rr in reps]
        pos = [tuple(f) for f in fixed] + [(p[k], q[k]) for k in range(len(reps))]
        weights = list(wf) + list(wn)
        nodes = []
        for kind, pq, w in zip(allkinds, pos, weights):
            for x, y in pl.expand([kind], [pq]):
                nodes.append([x, y, w])
        print(f"==> N={len(nodes)}: degree {deg}, min weight {wmin:.2e}, kinds new: "
              f"{ {k: sum(1 for rr in reps if rr[0] == k) for k in ('axis', 'diag', 'gen')} }", flush=True)
        log.append({"N": len(nodes), "degree": deg, "wmin": float(wmin), "nodes": nodes})
        fixed = np.array(pos)
        kinds = allkinds
        if args.out:
            json.dump(log, open(args.out, "w"))


if __name__ == "__main__":
    main()
