#!/usr/bin/env python3
"""C3 triangle rules at N = Z from a hexagonal lattice plus its dual honeycomb in a central disk.

Idea (Joerg, 2026-12-05): take a lattice that is a little too coarse for N nodes and reach N with
the dual honeycomb lattice (the centres of the lattice triangles) inside a disk around the
centroid; the radius of the disk is whatever gives exactly N nodes.

All in square-root barycentric angle space: with s_i = sqrt(lambda_i) the triangle is the positive
octant of the unit sphere, where the equilibrium measure is uniform. The lattice lives in the
tangent plane at the centroid (azimuthal equidistant map, as code/triangle_ring_lattice_start.py),
with rows parallel to the edges.

Start:
- optional outer rings min_i arcsin(s_i) = (a + c k) h, h = pi / (n + 2), kept while
  d_k <= r * d_centroid (r = --ring-fraction, 0 means no rings), about one node per h of ring
  length, equally spaced; the lattice then starts half a ring spacing inside the last ring,
  without rings at a distance --edge-cut * h from the edges;
- the hexagonal lattice L (spacing g) is invariant under the rotation by 120 degrees about the
  centroid, which is a lattice point. Its two cosets L + t and L + 2 t, t = (b1 + b2) / 3, are
  the centres of the up and down triangles: together the honeycomb, the dual lattice. Each coset
  is C3 invariant on its own;
- the disk has radius f * d_centroid (f = --disk-fraction). The spacing g is the largest one
  (factor steps of 0.1 %) for which lattice + honeycomb in the disk hold at least N nodes; surplus
  honeycomb orbits are dropped from the rim of the disk, so the disk shrinks to exactly N;
- the centroid is a node exactly when N = 1 mod 3; with --lattice-coset dual the lattice is the
  coset L + t and the honeycomb is L and L + 2 t.
One deterministic solve with code/cubature_generic.py (symmetry chiral = C3), no ladder, no random
numbers.

Usage:
    python code/triangle_honeycomb_start.py --degree 53 --out rules/minimal_pointcount_for_degree_n_PI/triangle
    python code/triangle_honeycomb_start.py --degree 53 --start-out start53.json --no-solve
"""
import argparse
import json
from rule_io import unpack_rule, dumps_rule
import math
import os
import shlex
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubature_generic as cg
import triangle_ring_start as trs
import triangle_ring_lattice_start as trl


def coset_points(spacing, offset, cut, radius=None):
    """Sphere points of the lattice coset L + offset (offset in units of t = (b1 + b2) / 3).

    Keep the points with min_i arcsin(s_i) >= cut and, if radius is given, with geodesic distance
    to the centroid <= radius. Return (points, distances to the centroid)."""
    b1 = np.array([0.0, spacing])
    b2 = np.array([math.sqrt(3.0) / 2.0 * spacing, 0.5 * spacing])
    shift = offset * (b1 + b2) / 3.0
    reach = int(math.ceil(1.2 / spacing)) + 2
    pts = []
    dists = []
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            p = i * b1 + j * b2 + shift
            r = math.hypot(p[0], p[1])
            if r > 1.2:
                continue
            if radius is not None and r > radius + 1e-12:
                continue
            s = trl.tangent_to_sphere(p[0], p[1])
            if np.min(s) <= 0.0:
                continue
            if math.asin(min(1.0, float(np.min(s)))) >= cut:
                pts.append(s)
                dists.append(r)
    return pts, dists


def ring_part(degree, first_row, ring_spacing, ring_fraction):
    """Outer rings: distances and orbits per ring (about one node per h of ring length)."""
    if ring_fraction <= 0.0:
        return [], []
    h = math.pi / (degree + 2)
    dists = [d for d in trs.ring_distances(degree, first_row, ring_spacing)
             if d <= ring_fraction * trs.CENTROID_DISTANCE]
    counts = [max(1, int(round(trs.ring_side_length(d) / h))) for d in dists]
    return dists, counts


def orbit_groups(sphere_points):
    """Index lists of the C3 orbits (one or three points) of a C3 invariant point set."""
    bary = np.asarray(sphere_points).reshape(-1, 3) ** 2
    taken = np.zeros(len(bary), dtype=bool)
    groups = []
    for idx, lam in enumerate(bary):
        if taken[idx]:
            continue
        taken[idx] = True
        if np.max(np.abs(lam - 1.0 / 3.0)) < 1e-12:
            groups.append([idx])
            continue
        grp = [idx]
        for shift in (1, 2):
            dist = np.max(np.abs(bary - np.roll(lam, shift)), axis=1)
            j = int(np.argmin(dist))
            if dist[j] > 1e-9 or taken[j]:
                raise ValueError("point set is not C3 invariant")
            taken[j] = True
            grp.append(j)
        groups.append(grp)
    return groups


def lattice_and_dual(spacing, cut, disk, centroid, coset):
    """Lattice points (whole region) and honeycomb points (disk), centroid handled by N mod 3.

    Return (lattice points, honeycomb points sorted by distance to the centroid, their distances)."""
    base_offset = 0 if coset == "lattice" else 1
    dual_offsets = [o for o in (0, 1, 2) if o != base_offset]
    lattice, ldist = coset_points(spacing, base_offset, cut)
    dual = []
    ddist = []
    for o in dual_offsets:
        p, d = coset_points(spacing, o, cut, disk)
        dual.extend(p)
        ddist.extend(d)
    # sort whole C3 orbits by their distance to the centroid (the three points of an orbit have the
    # same distance), so that cutting the list at the rim keeps the set C3 invariant
    groups = orbit_groups(dual)
    groups.sort(key=lambda grp: (round(ddist[grp[0]], 12), grp[0]))
    dual = [dual[k] for grp in groups for k in grp]
    ddist = [ddist[k] for grp in groups for k in grp]
    # the centroid is a node only if N = 1 mod 3
    if not centroid:
        lattice = [p for p, d in zip(lattice, ldist) if d > 1e-12]
        keep = [k for k, d in enumerate(ddist) if d > 1e-12]
        dual = [dual[k] for k in keep]
        ddist = [ddist[k] for k in keep]
    return lattice, dual, ddist


def build_start(degree, extra=0, disk_fraction=0.5, ring_fraction=0.0, edge_cut=0.5, first_row=0.75,
                ring_spacing=0.96, coset="lattice"):
    """Return a dict with the start: Z, N, ring data, lattice and honeycomb sphere points."""
    z = cg.counting_value("simplex", 2, degree)
    target = z + extra
    if target % 3 == 2:
        target = target + 1
    centroid = target % 3
    h = math.pi / (degree + 2)
    dists, counts = ring_part(degree, first_row, ring_spacing, ring_fraction)
    if dists:
        cut = dists[-1] + 0.5 * ring_spacing * h
    else:
        cut = edge_cut * h
    ring_nodes = 3 * sum(counts)
    want = target - ring_nodes
    disk = disk_fraction * trs.CENTROID_DISTANCE
    g0 = math.sqrt(math.pi / (math.sqrt(3.0) * target))
    best = None
    # the largest spacing whose lattice + honeycomb disk holds at least the remaining nodes
    for step in range(0, 1500):
        g = g0 * (1.0 + 0.001 * (1000 - step))
        lattice, dual, ddist = lattice_and_dual(g, cut, disk, centroid, coset)
        if len(lattice) + len(dual) >= want and len(lattice) <= want:
            best = (g, lattice, dual, ddist)
            break
    if best is None:
        raise ValueError("no spacing reaches N")
    g, lattice, dual, ddist = best
    surplus = len(lattice) + len(dual) - want
    if surplus % 3 != 0:
        raise ValueError(f"surplus {surplus} is not a multiple of 3")
    dual = dual[:len(dual) - surplus]
    ddist = ddist[:len(ddist) - surplus]
    radius = ddist[-1] if ddist else 0.0
    return {
        "Z": z,
        "N": target,
        "centroid": centroid,
        "ring_distances": dists,
        "ring_orbits": counts,
        "spacing_h": g / h,
        "disk_radius": radius / trs.CENTROID_DISTANCE,
        "lattice": np.array(lattice),
        "dual": np.array(dual),
        "cut_h": cut / h,
    }


def orbit_representatives(sphere_points):
    """One barycentric representative (lambda_2, lambda_3) per C3 orbit of a C3 invariant set."""
    bary = np.asarray(sphere_points) ** 2
    taken = np.zeros(len(bary), dtype=bool)
    reps = []
    for idx, lam in enumerate(bary):
        if taken[idx]:
            continue
        taken[idx] = True
        if np.max(np.abs(lam - 1.0 / 3.0)) < 1e-12:
            reps.append(np.array([1.0 / 3.0, 1.0 / 3.0]))
            continue
        reps.append(lam[1:])
        for shift in (1, 2):
            image = np.roll(lam, shift)
            dist = np.max(np.abs(bary - image), axis=1)
            j = int(np.argmin(dist))
            if dist[j] > 1e-9 or taken[j]:
                raise ValueError("point set is not C3 invariant")
            taken[j] = True
    return reps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--extra", type=int, default=0, help="target N = Z + extra (rounded up to a C3 count)")
    parser.add_argument("--disk-fraction", type=float, default=0.5,
                        help="largest disk radius for the honeycomb, as a fraction of the centroid distance")
    parser.add_argument("--ring-fraction", type=float, default=0.0,
                        help="keep outer rings up to this fraction of the centroid distance (0: no rings)")
    parser.add_argument("--edge-cut", type=float, default=0.5,
                        help="without rings: lattice points at least this many h from the edges")
    parser.add_argument("--first-row", type=float, default=0.75, help="distance of ring 0 in units of h")
    parser.add_argument("--spacing", type=float, default=0.96, help="ring spacing in units of h")
    parser.add_argument("--lattice-coset", default="lattice", choices=["lattice", "dual"],
                        help="lattice through the centroid, or shifted to a triangle centre")
    parser.add_argument("--out", default=None, help="output JSON file or directory for the rule")
    parser.add_argument("--start-out", default=None, help="write the start (barycentric nodes) and the result here")
    parser.add_argument("--no-solve", action="store_true", help="only build and write the start")
    args = parser.parse_args()

    degree = args.degree
    start = build_start(degree, args.extra, args.disk_fraction, args.ring_fraction, args.edge_cut,
                        args.first_row, args.spacing, args.lattice_coset)
    base_basis = cg.SimplexBasis(2, degree)
    group_transforms, sym_basis = cg.prepare_symmetry(base_basis, "chiral")
    ring_reps = []
    for d, m in zip(start["ring_distances"], start["ring_orbits"]):
        ring_reps.extend(trs.ring_points(d, int(m)))
    ring_reps = np.array(ring_reps).reshape(-1, 3)
    points = [row[1:] for row in ring_reps * ring_reps]
    inner = list(start["lattice"]) + list(start["dual"])
    points.extend(orbit_representatives(inner))
    orbits = cg._initialize_simplex_orbits_from_points(points, group_transforms)
    num_points = sum(orb.size for orb in orbits)
    ring_text = " ".join(str(3 * int(m)) for m in start["ring_orbits"])
    cg.log_message(
        f"degree {degree} Z={start['Z']} N={num_points} rings={len(start['ring_distances'])} [{ring_text}]"
        f" lattice={len(start['lattice'])} honeycomb={len(start['dual'])} g/h={start['spacing_h']:.3f}"
        f" disk={start['disk_radius']:.3f} centroid={start['centroid']} M_G={sym_basis.num_basis}"
    )
    if num_points != start["N"]:
        cg.log_message(f"orbit count mismatch: {num_points} != {start['N']}")
        return 1
    command_args = ["--degree", str(degree), "--extra", str(args.extra),
                    "--disk-fraction", str(args.disk_fraction)]
    if args.ring_fraction > 0.0:
        command_args += ["--ring-fraction", str(args.ring_fraction),
                         "--first-row", str(args.first_row), "--spacing", str(args.spacing)]
    else:
        command_args += ["--edge-cut", str(args.edge_cut)]
    if args.lattice_coset != "lattice":
        command_args += ["--lattice-coset", args.lattice_coset]
    command = "python code/triangle_honeycomb_start.py " + shlex.join(command_args)
    all_nodes = []
    for lam in ring_reps * ring_reps:
        for shift in range(3):
            image = np.roll(lam, shift)
            all_nodes.append([float(image[1]), float(image[2])])
    for s in inner:
        lam = np.asarray(s) ** 2
        all_nodes.append([float(lam[1]), float(lam[2])])
    record = {
        "degree": degree,
        "Z": start["Z"],
        "N": num_points,
        "ring_distances_h": [d / (math.pi / (degree + 2)) for d in start["ring_distances"]],
        "points_per_ring": ring_text.split(),
        "lattice_points": len(start["lattice"]),
        "honeycomb_points": len(start["dual"]),
        "lattice_spacing_h": start["spacing_h"],
        "disk_radius_fraction": start["disk_radius"],
        "centroid": start["centroid"],
        "command": command,
        "start_nodes": all_nodes,
    }
    if args.no_solve:
        if args.start_out:
            with open(args.start_out, "w", encoding="utf-8") as handle:
                json.dump(record, handle)
        return 0
    started = time.time()
    solution = cg.solve_from_single_start(sym_basis, orbits)
    elapsed = time.time() - started
    record["time"] = elapsed
    record["quality"] = None if solution is None else solution.quality
    if solution is not None:
        record["nodes"] = np.asarray(solution.nodes).tolist()
        record["weights"] = np.asarray(solution.weights).tolist()
    if args.start_out:
        with open(args.start_out, "w", encoding="utf-8") as handle:
            if "weights" in record:
                handle.write(dumps_rule(record))
            else:
                json.dump(record, handle)
    if solution is None:
        cg.log_message(f"no rule ({elapsed:.1f}s)")
        return 1
    output_path, rule_id, monomial_err = cg.save_atlas_rule_json(
        args.out, "simplex", 2, degree, solution, "chiral", command
    )
    if output_path is None:
        cg.log_message(f"REJECTED {rule_id}: residual {monomial_err:.2e} ({elapsed:.1f}s)")
        return 1
    with open(output_path, "r", encoding="utf-8") as handle:
        rule = unpack_rule(json.load(handle))
    rule["method"] = (
        "Start of a C3 symmetric hexagonal lattice plus its dual honeycomb lattice in a disk around the "
        "centroid (disk radius chosen to give exactly N nodes), in square-root barycentric angle space; "
        "one solve with code/cubature_generic.py (variable projection, geodesic LM, boundary penalty)"
    )
    rule["reproduce"]["script"] = "code/triangle_honeycomb_start.py"
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(dumps_rule(rule).rstrip("\n"))
        handle.write("\n")
    cg.log_message(
        f"{solution.quality} {rule_id} residual {monomial_err:.2e} "
        f"bdist {solution.boundary_distance:.2e} -> {output_path} ({elapsed:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
