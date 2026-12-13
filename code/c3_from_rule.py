"""c3_from_rule: turn a triangle rule without C3 symmetry into a C3 (chiral) start with the same or a smaller node count and solve it.

The source rule R is first made exactly C3 symmetric by averaging over the rotations, (R + rR + r^2 R) / 3, which is a rule with 3N nodes.
Every node of R then stands for one C3 orbit with a third of its weight.
These N orbits are merged into the k orbits of the target count N_t = 3k + c (c = 1: one node at the centroid, the source node nearest to it).
The merge is an average-linkage clustering of the source nodes in the orbit distance d(i, j) = min over the rotations g of |x_i - g x_j|.
A rule that is a slightly perturbed C3 rule then gives back its own orbits (the three nodes of a perturbed orbit are close in this distance).
The representative of a cluster is the weight-averaged member after every member is rotated onto the first one; its weight is the cluster weight / 3.
The start is solved once with the solver of code/cubature_generic.py (symmetry chiral, stage V, A, B).
Everything is deterministic: no random numbers.
Option --symmetry mirror [--axis b] makes a mirror (D1) rule instead: the b nodes nearest to the axis stay on it, the rest is merged into pairs.
Usage: python code/c3_from_rule.py <rule.json> [--points N_t] [--weights varpro|joint] [--out <file or directory>] [--starts-out <file.json>]
Default N_t: the node count of the source if it is 0 or 1 mod 3, else one less.
The start (representatives and weights) and the result are written to --starts-out (default: starts-c3-<source id>.json next to --out)."""
import argparse
import json
from rule_io import unpack_rule, dumps_rule
import math
import os
import shlex
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubature_generic as G


def orbit_distance_matrix(points, linears, shifts):
    """matrix of min over the group elements g of |x_i - g x_j|, and the index of the minimising g"""
    # images[g, j, :] = g x_j
    images = np.einsum("gab,jb->gja", linears, points) + shifts[:, None, :]
    # distances[g, i, j] = |x_i - g x_j|
    distances = np.sqrt(((points[None, :, None, :] - images[:, None, :, :]) ** 2).sum(axis=-1))
    best_g = distances.argmin(axis=0)
    best = distances.min(axis=0)
    return best, best_g


def average_linkage(dist, k):
    """average-linkage agglomerative clustering of len(dist) items into k clusters (deterministic: ties by index)"""
    n = len(dist)
    clusters = [[i] for i in range(n)]
    # Sum of the pairwise distances between two clusters, and the cluster sizes
    link = dist.astype(float).copy()
    np.fill_diagonal(link, np.inf)
    sizes = np.ones(n)
    alive = np.ones(n, dtype=bool)
    count = n
    while count > k:
        mean = link / np.outer(sizes, sizes)
        mean[~alive, :] = np.inf
        mean[:, ~alive] = np.inf
        flat = int(np.argmin(mean))
        a = flat // n
        b = flat % n
        if a > b:
            a, b = b, a
        # Merge b into a
        clusters[a] = clusters[a] + clusters[b]
        clusters[b] = []
        link[a, :] = link[a, :] + link[b, :]
        link[:, a] = link[a, :]
        link[a, a] = np.inf
        sizes[a] = sizes[a] + sizes[b]
        alive[b] = False
        link[b, :] = np.inf
        link[:, b] = np.inf
        count = count - 1
    return [c for c in clusters if c]


def balanced_lloyd(pts, wts, clusters, k, linears, shifts, rounds):
    """Lloyd iterations in the orbit distance with balanced clusters: every representative takes exactly 3 source nodes
    (optimal assignment of the nodes to 3 k slots, scipy linear_sum_assignment); surplus nodes stay unassigned"""
    from scipy.optimize import linear_sum_assignment
    reps = []
    for members in clusters:
        reps.append(pts[members[0]])
    reps = np.array(reps)
    assign = None
    for it in range(rounds):
        # images[g, r, :] = g rep_r; cost[i, r] = min_g |x_i - g rep_r|^2
        images = np.einsum("gab,rb->gra", linears, reps) + shifts[:, None, :]
        d2 = ((pts[None, :, None, :] - images[:, None, :, :]) ** 2).sum(axis=-1)
        best_g = d2.argmin(axis=0)
        cost = d2.min(axis=0)
        slots = np.repeat(np.arange(k), 3)
        rows, cols = linear_sum_assignment(cost[:, slots])
        new_assign = [[] for _ in range(k)]
        for i, c in zip(rows, cols):
            new_assign[slots[c]].append(int(i))
        new_reps = []
        for r, members in enumerate(new_assign):
            # Rotate every member onto the representative: g maps rep to the image nearest x_i, so apply g^-1 to x_i
            aligned = []
            for i in members:
                g = best_g[i, r]
                aligned.append(np.linalg.solve(linears[g], pts[i] - shifts[g]))
            aligned = np.array(aligned)
            mw = wts[members]
            new_reps.append((aligned * mw[:, None]).sum(axis=0) / mw.sum())
        new_reps = np.array(new_reps)
        moved = float(np.abs(new_reps - reps).max())
        reps = new_reps
        assign = new_assign
        if moved < 1e-12:
            break
    return assign


def build_start(nodes, weights, target, linears, shifts, balanced=0):
    """representatives (cartesian) and per-node weights of the C3 start with target nodes"""
    centroid = np.array([1.0 / 3.0, 1.0 / 3.0])
    k = target // 3
    c = target % 3
    if c == 2:
        raise ValueError("a C3 rule on the triangle has 0 or 1 nodes mod 3")
    index = np.arange(len(nodes))
    reps = []
    rep_weights = []
    if c == 1:
        # The source node nearest to the centroid becomes the centroid orbit
        nearest = int(np.argmin(((nodes - centroid) ** 2).sum(axis=1)))
        reps.append(centroid.copy())
        rep_weights.append(float(weights[nearest]))
        index = index[index != nearest]
    pts = nodes[index]
    wts = weights[index]
    dist, best_g = orbit_distance_matrix(pts, linears, shifts)
    clusters = average_linkage(dist, k)
    if balanced > 0:
        clusters = balanced_lloyd(pts, wts, clusters, k, linears, shifts, balanced)
    # Clusters in a fixed order: by the smallest source index
    clusters.sort(key=min)
    scale = float(wts.sum()) / float(sum(wts[m].sum() for m in clusters))
    for members in clusters:
        first = members[0]
        aligned = []
        for j in members:
            g = best_g[first, j]
            aligned.append(linears[g] @ pts[j] + shifts[g])
        aligned = np.array(aligned)
        mw = wts[members]
        reps.append((aligned * mw[:, None]).sum(axis=0) / mw.sum())
        rep_weights.append(scale * float(mw.sum()) / 3.0)
    return np.array(reps), np.array(rep_weights), clusters


def run_mirror(args, source, nodes, weights, degree):
    """mirror (D1, x <-> y) variant: the b source nodes nearest to the axis become axis nodes, the rest is merged into pairs"""
    start_time = time.time()
    target = args.points if args.points > 0 else len(weights)
    axis = args.axis if args.axis > 0 else degree
    if (target - axis) % 2:
        axis += 1
    pairs = (target - axis) // 2
    base = G.SimplexBasis(2, degree)
    group_transforms, sym_basis = G.prepare_symmetry(base, "mirror")
    linears, shifts = G._stacked_transforms(group_transforms)
    # Axis nodes: smallest |x - y| (the mirror image of a node at distance d from the axis is at 2 d)
    order = np.argsort(np.abs(nodes[:, 0] - nodes[:, 1]), kind="stable")
    axis_idx = np.sort(order[:axis])
    rest = np.sort(order[axis:])
    reps = []
    rep_weights = []
    for i in axis_idx:
        reps.append([0.5 * (nodes[i, 0] + nodes[i, 1])] * 2)
        rep_weights.append(float(weights[i]))
    pts = nodes[rest]
    wts = weights[rest]
    dist, best_g = orbit_distance_matrix(pts, linears, shifts)
    clusters = average_linkage(dist, pairs)
    clusters.sort(key=min)
    for members in clusters:
        first = members[0]
        aligned = np.array([linears[best_g[first, j]] @ pts[j] + shifts[best_g[first, j]] for j in members])
        mw = wts[members]
        reps.append((aligned * mw[:, None]).sum(axis=0) / mw.sum())
        rep_weights.append(float(mw.sum()) / 2.0)
    reps = np.array(reps)
    rep_weights = np.array(rep_weights)
    rep_weights = rep_weights * (float(weights.sum()) / float(rep_weights[:axis].sum() + 2 * rep_weights[axis:].sum()))
    orbits = G._initialize_simplex_orbits_from_points(reps, group_transforms)
    for orb, w in zip(orbits, rep_weights):
        orb.weight_sqrt = math.sqrt(w)
    G.log_message(f"source {source['id']} N={len(weights)} -> mirror N={sum(o.size for o in orbits)} axis={axis} pairs={pairs}")
    solution = G.solve_from_single_start(sym_basis, orbits, verbose=False)
    elapsed = time.time() - start_time
    if solution is None:
        G.log_message(f"no solution ({elapsed:.1f} s)")
        sys.exit(1)
    command = "python code/c3_from_rule.py " + shlex.join(sys.argv[1:])
    out_path, rule_id, err = G.save_atlas_rule_json(args.out, "simplex", 2, degree, solution, "mirror", command)
    G.log_message(f"result {solution.quality} N={len(solution.weights)} res={solution.moment_residual:.2e} bdist={solution.boundary_distance:+.2e} file={out_path} ({elapsed:.1f} s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rule")
    parser.add_argument("--points", type=int, default=0)
    parser.add_argument("--weights", choices=("joint", "varpro"), default="varpro")
    parser.add_argument("--symmetry", choices=("chiral", "mirror"), default="chiral", help="target group: chiral (C3) or mirror (D1, x <-> y)")
    parser.add_argument("--axis", type=int, default=0, help="mirror only: number of nodes on the mirror axis (default: about the degree, parity of the target)")
    parser.add_argument("--balanced", type=int, default=0, help="Lloyd rounds with clusters of exactly 3 nodes after the linkage (default 0: off)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--starts-out", default=None)
    args = parser.parse_args()
    G.WEIGHT_MODE = args.weights
    G.STARTS_RECORD = []
    with open(args.rule, encoding="utf-8") as fh:
        source = unpack_rule(json.load(fh))
    if source["domain"] != "triangle":
        raise ValueError("only triangle rules")
    degree = int(source["degree"])
    nodes = np.array(source["nodes"], dtype=float)
    weights = np.array(source["weights"], dtype=float)
    # Weights of the solver sum to 1 (area 1/2 in the atlas)
    weights = weights / weights.sum()
    target = args.points
    if args.symmetry == "mirror":
        run_mirror(args, source, nodes, weights, degree)
        return
    if target <= 0:
        target = len(weights) if len(weights) % 3 != 2 else len(weights) - 1
    start_time = time.time()
    base = G.SimplexBasis(2, degree)
    group_transforms, sym_basis = G.prepare_symmetry(base, "chiral")
    linears, shifts = G._stacked_transforms(group_transforms)
    reps, rep_weights, clusters = build_start(nodes, weights, target, linears, shifts, args.balanced)
    orbits = G._initialize_simplex_orbits_from_points(reps, group_transforms)
    for orb, w in zip(orbits, rep_weights):
        orb.weight_sqrt = math.sqrt(w)
    sizes = [len(c) for c in clusters]
    G.log_message(
        f"source {source['id']} N={len(weights)} -> C3 N={sum(o.size for o in orbits)} orbits={len(orbits)} "
        f"equations={sym_basis.num_basis if hasattr(sym_basis, 'num_basis') else '?'} "
        f"cluster sizes {dict((s, sizes.count(s)) for s in sorted(set(sizes)))}"
    )
    solution = G.solve_from_single_start(sym_basis, orbits, verbose=False)
    elapsed = time.time() - start_time
    command = "python code/c3_from_rule.py " + shlex.join(sys.argv[1:])
    record = {
        "source": source["id"],
        "degree": degree,
        "target_points": target,
        "command": command,
        "seed": None,
        "start_representatives": np.column_stack((reps, rep_weights)).tolist(),
        "seconds": elapsed,
        "result": None,
    }
    out_path = None
    if solution is not None:
        out_path, rule_id, err = G.save_atlas_rule_json(args.out, "simplex", 2, degree, solution, "chiral", command)
        record["result"] = {
            "quality": solution.quality,
            "points": int(len(solution.weights)),
            "residual": float(solution.moment_residual),
            "boundary_distance": float(solution.boundary_distance),
            "file": out_path,
            "monomial_residual": float(err),
        }
        if out_path is not None:
            with open(out_path, encoding="utf-8") as fh:
                rule = unpack_rule(json.load(fh))
            rule["method"] = (
                f"C3 start from the rule {source['id']} (symmetrised over the rotations, its nodes clustered into C3 orbits, "
                f"code/c3_from_rule.py), solved with the generic solver of code/cubature_generic.py (symmetry chiral)"
            )
            rule["author"] = "Claude (AI-assisted)"
            rule["reproduce"] = {"script": "code/c3_from_rule.py", "seed": None, "command": command}
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(dumps_rule(rule).rstrip("\n"))
                fh.write("\n")
    starts_path = args.starts_out
    if starts_path is None:
        base_dir = args.out if args.out and os.path.isdir(args.out) else os.path.dirname(os.path.abspath(args.out or "x"))
        starts_path = os.path.join(base_dir, f"starts-c3-{source['id']}.json")
    with open(starts_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh)
        fh.write("\n")
    if solution is None:
        G.log_message(f"no solution ({elapsed:.1f} s)")
        sys.exit(1)
    G.log_message(
        f"result {solution.quality} N={len(solution.weights)} res={solution.moment_residual:.2e} "
        f"bdist={solution.boundary_distance:+.2e} file={out_path} ({elapsed:.1f} s)"
    )


if __name__ == "__main__":
    main()
