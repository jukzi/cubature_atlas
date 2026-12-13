#!/usr/bin/env python3
"""Chiral (A4) tetrahedron rules from "equally spaced points on the 3-sphere" (Riesz energy start).

The map lambda_i = u_i^2 sends the unit 3-sphere S^3 onto the tetrahedron; the positive orthant
covers it once (the 3D form of code/triangle_sphere_energy_start.py). The group of the sphere
is the sign changes times the even permutations of the four coordinates (order 16 * 12 = 192).
An A4 orbit of 12 tetrahedron nodes is an orbit of 192 sphere points.

Start: the first points of a Kronecker sequence on S^3 (Hopf coordinates, fixed irrational
steps, no random numbers) that fall into the fundamental domain u_0 > u_1 > max(u_2, u_3) of the
orthant (1/12 of it), as many as the node count needs. Then the Riesz energy sum |x - y|^-s over
all 192 images is minimised (L-BFGS, deterministic). Fixed orbits: the centroid and extra 4-orbits
on the 3-fold axes (needed for enough unknowns, as in code/tetra_shell_start.py) are put in
before the relaxation and stay fixed. One deterministic solve with code/cubature_generic.py
(symmetry chiral = A4).

Usage:
    python code/tetra_sphere_energy_start.py --degree 25 --out rules/minimal_pointcount_for_degree_n_PI/tetra
"""
import argparse
import itertools
import json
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
from rule_io import unpack_rule, dumps_rule
from tetra_shell_start import axis_nodes, parity


def group_matrices():
    """The 192 signed even permutation matrices acting on the four sphere coordinates."""
    mats = []
    for perm in itertools.permutations(range(4)):
        if parity(perm) != 0:
            continue
        pm = np.zeros((4, 4))
        for i, p in enumerate(perm):
            pm[i, p] = 1.0
        for signs in range(16):
            d = np.diag([(-1.0) ** ((signs >> b) & 1) for b in range(4)])
            mats.append(d @ pm)
    return np.array(mats)


def kronecker_sphere(count):
    """First `count` points of a Kronecker sequence on S^3 (Hopf coordinates, uniform measure)."""
    # R_3 sequence: steps from the root of x^4 = x + 1
    phi = 1.2207440846057596
    alphas = np.array([phi ** -1, phi ** -2, phi ** -3])
    i = np.arange(1, count + 1)[:, None]
    t = np.mod(0.5 + i * alphas[None, :], 1.0)
    eta = np.arcsin(np.sqrt(t[:, 0]))
    a = 2.0 * math.pi * t[:, 1]
    b = 2.0 * math.pi * t[:, 2]
    return np.stack([np.cos(eta) * np.cos(a), np.cos(eta) * np.sin(a), np.sin(eta) * np.cos(b), np.sin(eta) * np.sin(b)], axis=1)


def in_domain(p):
    """A4 fundamental domain of the positive orthant: u0 > u1 > u2, u1 > u3."""
    p = np.abs(p)
    return (p[:, 0] > p[:, 1]) & (p[:, 1] > p[:, 2]) & (p[:, 1] > p[:, 3])


def initial_representatives(count):
    total = 192 * count
    while True:
        pts = np.abs(kronecker_sphere(total))
        pts = pts[in_domain(pts)]
        if len(pts) >= count:
            return pts[:count]
        total = total * 2


def energy_and_gradient(u, mats, fixed, s_exp, chunk=24):
    k = len(u) // 4
    U = u.reshape(k, 4)
    norms = np.linalg.norm(U, axis=1)
    X = U / norms[:, None]
    images = np.einsum("gij,kj->gki", mats, X).reshape(-1, 4)
    allp = np.vstack([images, fixed]) if fixed is not None and len(fixed) else images
    nmoving = images.shape[0]
    energy = 0.0
    gx = np.zeros_like(X)
    for lo in range(0, k, chunk):
        hi = min(k, lo + chunk)
        diff = X[lo:hi, None, :] - allp[None, :, :]
        r2 = np.einsum("ijk,ijk->ij", diff, diff)
        idx = np.arange(lo, hi)
        r2[idx - lo, idx] = np.inf
        rs = r2 ** (-0.5 * s_exp)
        w = np.ones_like(rs)
        w[:, nmoving:] = 2.0
        energy += float(np.sum(w * rs))
        wg = 2.0 * np.ones_like(rs)
        wg[:, nmoving:] = 1.0
        coeff = -s_exp * wg * rs / r2
        gx[lo:hi] = np.einsum("ij,ijk->ik", coeff, diff)
    radial = np.einsum("ik,ik->i", gx, X)
    gu = (gx - radial[:, None] * X) / norms[:, None]
    return energy, gu.reshape(-1)


def relax(reps, fixed, s_exp, max_iter):
    mats = group_matrices()
    res = minimize(energy_and_gradient, reps.reshape(-1), args=(mats, fixed, s_exp), jac=True,
                   method="L-BFGS-B", options={"maxiter": max_iter, "gtol": 1e-12, "ftol": 1e-15})
    U = res.x.reshape(-1, 4)
    return np.abs(U / np.linalg.norm(U, axis=1)[:, None]), res.fun, res.nit


def fixed_images(points):
    mats = group_matrices()
    imgs = np.einsum("gij,kj->gki", mats, np.array(points)).reshape(-1, 4)
    return np.unique(np.round(imgs, 12), axis=0)


def build_start(degree, extra, axis, s_exp, max_iter):
    z = cg.counting_value("simplex", 3, degree)
    target = z + extra
    fixed_pts = []
    centroid = 0
    rest = target - 4 * axis
    if rest % 12 == 1:
        centroid = 1
    elif rest % 12 != 0:
        rest = rest + (12 - rest % 12)
    k = (rest - centroid) // 12
    if centroid:
        fixed_pts.append(np.array([0.5, 0.5, 0.5, 0.5]))
    if axis:
        seeds = [np.array([0.5, 0.5, 0.5, 0.5])]
        fixed_pts.extend(axis_nodes(seeds, axis))
    fixed = fixed_images(fixed_pts) if fixed_pts else None
    reps = initial_representatives(k)
    X, energy, nit = relax(reps, fixed, s_exp, max_iter)
    return z, 12 * k + 4 * axis + centroid, centroid, fixed_pts, X


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--extra", type=int, default=0)
    parser.add_argument("--riesz", type=float, default=6.0)
    parser.add_argument("--max-iter", type=int, default=1500)
    parser.add_argument("--out", default=None)
    parser.add_argument("--start-out", default=None)
    parser.add_argument("--no-solve", action="store_true")
    args = parser.parse_args()
    degree = args.degree
    base_basis = cg.SimplexBasis(3, degree)
    group_transforms, sym_basis = cg.prepare_symmetry(base_basis, "chiral")
    axis = 0
    started = time.time()
    while True:
        z, n_nodes, centroid, fixed_pts, X = build_start(degree, args.extra, axis, args.riesz, args.max_iter)
        points = [row[1:] ** 2 for row in X]
        for p in fixed_pts:
            points.append((p ** 2)[1:])
        orbits = cg._initialize_simplex_orbits_from_points(points, group_transforms)
        unknowns = sum(orb.spatial_dof + 1 for orb in orbits)
        if unknowns >= sym_basis.num_basis or axis > 200:
            break
        axis += 1
    num_points = sum(orb.size for orb in orbits)
    cg.log_message(f"degree {degree} Z={z} N={num_points} axis={axis} centroid={centroid} unknowns={unknowns} "
                   f"M_G={sym_basis.num_basis} energy {time.time() - started:.1f}s")
    command = "python code/tetra_sphere_energy_start.py " + shlex.join(
        ["--degree", str(degree), "--extra", str(args.extra), "--riesz", str(args.riesz), "--max-iter", str(args.max_iter)])
    record = {"degree": degree, "Z": z, "N": num_points, "axis": axis, "riesz": args.riesz, "command": command,
              "seed": None, "start_nodes": [list(map(float, p)) for p in points]}
    if args.no_solve:
        if args.start_out:
            with open(args.start_out, "w", encoding="utf-8") as handle:
                json.dump(record, handle)
        return 0
    started = time.time()
    solution = cg.solve_from_single_start(sym_basis, orbits)
    elapsed = time.time() - started
    if solution is None:
        cg.log_message(f"no rule ({elapsed:.1f}s)")
        return 1
    output_path, rule_id, monomial_err = cg.save_atlas_rule_json(args.out, "simplex", 3, degree, solution, "chiral", command)
    if output_path is None:
        cg.log_message(f"REJECTED {rule_id}: residual {monomial_err:.2e} ({elapsed:.1f}s)")
        return 1
    with open(output_path, "r", encoding="utf-8") as handle:
        rule = unpack_rule(json.load(handle))
    rule["method"] = (
        "Equally spaced points on the 3-sphere: lambda_i = u_i^2 maps S^3 onto the tetrahedron, A4 orbits are orbits "
        "of the signed even permutations; start from a Kronecker sequence on S^3, minimum of the Riesz energy "
        f"(s = {args.riesz}), extra 4-orbits on the 3-fold axes for enough unknowns, one solve with "
        "code/cubature_generic.py (variable projection, geodesic LM, boundary penalty)")
    rule["reproduce"]["script"] = "code/tetra_sphere_energy_start.py"
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(dumps_rule(rule).rstrip("\n"))
        handle.write("\n")
    cg.log_message(f"{solution.quality} {rule_id} residual {monomial_err:.2e} bdist {solution.boundary_distance:.2e} "
                   f"-> {output_path} ({elapsed:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
