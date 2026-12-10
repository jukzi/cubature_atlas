#!/usr/bin/env python3
"""C3 triangle rules at N = Z from "equally spaced points on the sphere" (Riesz energy start).

Question (Joerg, 2026-12-04): can the search be read as putting equally spaced points on a
(half) sphere? For the triangle the map lambda_i = s_i^2 sends the unit sphere S^2 onto the
triangle; the positive octant covers it once. Uniform measure on S^2 becomes the Dirichlet(1/2,
1/2, 1/2) measure on the triangle, the equilibrium measure of the triangle, which the nodes of
near-optimal rules follow. A C3 orbit of 3 triangle nodes is an orbit of 24 sphere points under
the pyritohedral group T_h (sign changes times cyclic shifts); the centroid is the orbit of 8
points (+-1, +-1, +-1) / sqrt(3).

Start: the C3 orbit count for N = Z (rounded up to a C3 count, as in triangle_ring_start.py),
initial representatives from a spherical Fibonacci lattice (the first total size M whose
points in the region s_1 = max s_i of the positive octant give exactly that orbit count), then
the Riesz s-energy of all T_h images is minimised (L-BFGS, deterministic). With beta = 1 this is
the plain "equally spaced points on the sphere" picture: a point near the edge s_1 = 0 sees its
mirror image at twice its distance, so the first row lies about half a spacing from the edge
(this is the boundary layer of the Dirichlet(1/2) weight). The Lebesgue weight of the atlas has
the first row at about 0.77 spacing (Bessel j_{0,1}); beta > 1 makes the interaction with points
in other octants (the mirror images) stronger, which moves the first row inward.

One deterministic solve with code/cubature_generic.py (symmetry chiral = C3), no random numbers.

Usage:
    python code/triangle_sphere_energy_start.py --degree 21 --start-out s21.json --no-solve
    python code/triangle_sphere_energy_start.py --degree 21 --beta 1 --out rules/minimal_pointcount_for_degree_n_PI/triangle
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
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubature_generic as cg


def th_matrices():
    """The 24 matrices of T_h: cyclic shifts of the coordinates times sign changes."""
    mats = []
    for shift in range(3):
        perm = np.roll(np.eye(3), shift, axis=0)
        for signs in range(8):
            d = np.diag([(-1.0) ** ((signs >> b) & 1) for b in range(3)])
            mats.append(d @ perm)
    return np.array(mats)


def fibonacci_sphere(total):
    """Spherical Fibonacci lattice with the given number of points (deterministic)."""
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    i = np.arange(total) + 0.5
    z = 1.0 - 2.0 * i / total
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = 2.0 * math.pi * i / golden
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def fundamental_points(total):
    """Fibonacci points in the region s_1 > s_2, s_1 > s_3 of the positive octant."""
    pts = fibonacci_sphere(total)
    keep = (pts[:, 0] > 0) & (pts[:, 1] > 0) & (pts[:, 2] > 0)
    keep = keep & (pts[:, 0] > pts[:, 1]) & (pts[:, 0] > pts[:, 2])
    return pts[keep]


def initial_representatives(orbits):
    """First Fibonacci size whose fundamental region holds exactly the wanted number of points."""
    total = max(24, 24 * orbits - 48)
    while True:
        pts = fundamental_points(total)
        if len(pts) == orbits:
            return pts, total
        total = total + 1


def octant_ids(points):
    """Index 0..7 of the octant of each point (sign pattern)."""
    bits = (points < 0).astype(int)
    return bits[:, 0] + 2 * bits[:, 1] + 4 * bits[:, 2]


def energy_and_gradient(u, mats, fixed, s_exp, beta):
    """Riesz energy of all T_h images of the representatives (up to the factor 12), and its gradient.

    E = sum_i sum_{b != i} w_ib |x_i - P_b|^-s, P all images and the fixed points, w = beta for
    images in another octant than x_i. Gradient with respect to the unnormalised u (x = u / |u|)."""
    k = len(u) // 3
    U = u.reshape(k, 3)
    norms = np.linalg.norm(U, axis=1)
    X = U / norms[:, None]
    images = np.einsum("gij,kj->gki", mats, X).reshape(-1, 3)
    if fixed is not None:
        allp = np.vstack([images, fixed])
    else:
        allp = images
    diff = X[:, None, :] - allp[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", diff, diff)
    # exclude the point itself (identity image, index 0 * k + i)
    idx = np.arange(k)
    r2[idx, idx] = np.inf
    own = octant_ids(X)
    other = octant_ids(allp)
    w = np.where(own[:, None] == other[None, :], 1.0, beta)
    if fixed is not None:
        # a pair with a fixed point appears once per image in the full sum, a pair of two moving
        # points twice: count the fixed points double, so E is the full energy / 12 for every pair
        w[:, images.shape[0]:] = 2.0 * w[:, images.shape[0]:]
    rs = r2 ** (-0.5 * s_exp)
    energy = float(np.sum(w * rs))
    # dE/dx_i: a moving pair changes from both ends (images equivariant), a fixed pair from one end
    wg = 2.0 * w
    if fixed is not None:
        wg[:, images.shape[0]:] = w[:, images.shape[0]:]
    coeff = -s_exp * wg * rs / r2
    gx = np.einsum("ij,ijk->ik", coeff, diff)
    # chain rule through x = u / |u|
    radial = np.einsum("ik,ik->i", gx, X)
    gu = (gx - radial[:, None] * X) / norms[:, None]
    return energy, gu.reshape(-1)


def relax(reps, centroid, s_exp, beta, max_iter):
    """Minimise the Riesz energy; return the relaxed unit representatives and the energy."""
    mats = th_matrices()
    fixed = None
    if centroid:
        fixed = np.array([[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)], dtype=float) / math.sqrt(3.0)
    res = minimize(
        energy_and_gradient,
        reps.reshape(-1),
        args=(mats, fixed, s_exp, beta),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "gtol": 1e-12, "ftol": 1e-15},
    )
    U = res.x.reshape(-1, 3)
    X = np.abs(U / np.linalg.norm(U, axis=1)[:, None])
    return X, res.fun, res.nit


def build_start(degree, extra=0, s_exp=4.0, beta=1.0, max_iter=2000):
    """Return (Z, N, centroid, Fibonacci size, relaxed sphere representatives in the positive octant)."""
    z = cg.counting_value("simplex", 2, degree)
    target = z + extra
    if target % 3 == 2:
        target = target + 1
    centroid = target % 3
    orbits = target // 3
    reps, total = initial_representatives(orbits)
    X, _, _ = relax(reps, centroid, s_exp, beta, max_iter)
    return z, target, centroid, total, X


def start_nodes(bary, centroid):
    """All start nodes (lambda_2, lambda_3), the C3 images of every representative."""
    out = []
    for row in bary:
        for shift in range(3):
            lam = np.roll(row, shift)
            out.append([float(lam[1]), float(lam[2])])
    if centroid:
        out.append([1.0 / 3.0, 1.0 / 3.0])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--extra", type=int, default=0, help="target N = Z + extra (rounded up to a C3 count)")
    parser.add_argument("--riesz", type=float, default=4.0, help="Riesz exponent s of the energy |x - y|^-s")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="factor for the interaction with images in other octants (1 = plain equal spacing on the sphere)")
    parser.add_argument("--max-iter", type=int, default=2000, help="L-BFGS iterations of the energy minimisation")
    parser.add_argument("--out", default=None, help="output JSON file or directory for the rule")
    parser.add_argument("--start-out", default=None, help="write the start (barycentric nodes) and the result here")
    parser.add_argument("--no-solve", action="store_true", help="only build and write the start")
    args = parser.parse_args()

    degree = args.degree
    started = time.time()
    z, target, centroid, total, X = build_start(degree, args.extra, args.riesz, args.beta, args.max_iter)
    energy_time = time.time() - started
    bary = X * X
    points = [row[1:] for row in bary]
    if centroid:
        points.append(np.array([1.0 / 3.0, 1.0 / 3.0]))
    base_basis = cg.SimplexBasis(2, degree)
    group_transforms, sym_basis = cg.prepare_symmetry(base_basis, "chiral")
    orbits = cg._initialize_simplex_orbits_from_points(points, group_transforms)
    num_points = sum(orb.size for orb in orbits)
    cg.log_message(
        f"degree {degree} Z={z} N={num_points} fibonacci={total} riesz={args.riesz} beta={args.beta}"
        f" centroid={centroid} M_G={sym_basis.num_basis} energy {energy_time:.1f}s"
    )
    command = "python code/triangle_sphere_energy_start.py " + shlex.join(
        ["--degree", str(degree), "--extra", str(args.extra), "--riesz", str(args.riesz),
         "--beta", str(args.beta), "--max-iter", str(args.max_iter)]
    )
    record = {
        "degree": degree,
        "Z": z,
        "N": num_points,
        "fibonacci_size": total,
        "riesz": args.riesz,
        "beta": args.beta,
        "centroid": centroid,
        "command": command,
        "seed": None,
        "start_nodes": start_nodes(bary, centroid),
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
        "Equally spaced points on the sphere: lambda_i = s_i^2 maps S^2 onto the triangle, C3 orbits are "
        "orbits of the pyritohedral group T_h; start from a spherical Fibonacci lattice, minimum of the "
        f"Riesz energy (s = {args.riesz}, mirror factor beta = {args.beta}), one solve with "
        "code/cubature_generic.py (variable projection, geodesic LM, boundary penalty)"
    )
    rule["reproduce"]["script"] = "code/triangle_sphere_energy_start.py"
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
