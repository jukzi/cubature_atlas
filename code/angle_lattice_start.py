#!/usr/bin/env python3
"""Solve square or cube rules from an exact lattice in angle coordinates.

In theta = arccos(x) the square and the cube are flat boxes [0, pi]^d. A
near-optimal rule there is close to a lattice: on the square the checkerboard
(all indices of the same parity), on the cube the body-centred cubic lattice
(BCC). With R rows (planes) per direction the lattice has

    square: (R^2 + 1) / 2 or (R^2 - 1) / 2 nodes (R odd), R^2 / 2 (R even),
    cube:   (R^3 + 3 R) / 4 nodes (R odd), R^3 / 4 (R even).

The lattice is a good start for degree n when this count is close to the
counting value Z(n) (see analysis "Grade mit fast exaktem Winkelgitter").
Both lattices are centrally symmetric, so the degree should be odd. With R odd
they have the full symmetry of the domain; with R even only the diagonal
mirrors and the point reflection (square D2, cube D3d).

Findings (2026-12-16, central symmetry): the full lattice solves the square
degrees 11, 23 (2 corner nodes removed), 25, 37, 49, 63 at N = Z or Z + 1
directly, but none of 75, 89, 101, 115, 127, also not with corner nodes removed
down to Z. A lattice with fewer nodes than Z never has enough unknowns.

Rows: index i = 0 .. R-1, theta_i = a + i g with 2 a + (R - 1) g = pi. The
outermost row sits at a = EDGE_RATIO * g with EDGE_RATIO = j_{0,1} / pi
(first Gauss node in angle units near a boundary where the measure is
sin(theta) d theta ~ theta d theta, Bessel J0 limit).

The start is clustered into orbits of the chosen symmetry and solved once with
solve_from_single_start of cubature_generic.py (no node removal, no ladder).
Fully deterministic, no random numbers.

Usage:
    python code/angle_lattice_start.py --domain square --degree 25 --rows 15 --parity even --symmetry central --out rule.json
    python code/angle_lattice_start.py --domain cube --degree 35 --rows 20 --parity even --symmetry central --out rule.json
"""
import argparse
import itertools
import math
import os
import shlex
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cubature_generic as cg  # noqa: E402 (sets BLAS threads before numpy)
import numpy as np  # noqa: E402

# j_{0,1} / pi: first zero of the Bessel function J0 divided by pi.
EDGE_RATIO = 2.404825557695773 / math.pi
# Rotation of the lattice in units of a / pi (a = boundary offset); calibrated
# on the square degrees 11, 25, 37, 49 (all solved with 0.25).
DEFAULT_ROTATION = 0.25


def lattice_theta(dimension, rows, parity, edge_ratio):
    """Angle coordinates of the checkerboard (d = 2) or BCC (d = 3) lattice.

    parity "even": the class of the corner index (0, ..., 0) is used
    (all indices even, plus all odd); "odd": the other class (square only).
    """
    spacing = math.pi / (rows - 1 + 2.0 * edge_ratio)
    offset = edge_ratio * spacing
    axis = offset + spacing * np.arange(rows)
    grids = np.meshgrid(*([np.arange(rows)] * dimension), indexing="ij")
    index = np.stack([grid.ravel() for grid in grids], axis=1)
    if dimension == 2:
        keep = (index.sum(axis=1) % 2) == (0 if parity == "even" else 1)
    else:
        same = np.all(index % 2 == (index[:, :1] % 2), axis=1)
        keep = same
    return axis[index[keep]], offset, axis[index[~keep]]


def add_centre_nodes(theta, others, extra):
    """Add extra nodes in the middle, as a second lattice (square only).

    If extra is odd, the centre itself is added first; then pairs of the
    other parity class (the dual sites), nearest to the centre first, each
    pair symmetric about the centre. Ties are broken by the polar angle.
    """
    centre = 0.5 * math.pi
    added = []
    if extra % 2 == 1:
        added.append([centre, centre])
        extra -= 1
    offset = others - centre
    radius = np.round(np.hypot(offset[:, 0], offset[:, 1]), 9)
    polar = np.round(np.mod(np.arctan2(offset[:, 1], offset[:, 0]), math.pi), 9)
    candidates = (radius > 1e-9) & (polar < math.pi - 1e-9)
    order = np.lexsort((polar[candidates], radius[candidates]))
    chosen = offset[candidates][order][: extra // 2]
    for vector in chosen:
        added.append(list(centre + vector))
        added.append(list(centre - vector))
    if len(added) == 0:
        return theta
    return np.vstack([theta, np.array(added)])


def rotate_theta(theta, angle):
    """Rotate angle coordinates about the centre of [0, pi]^d.

    Square: rotation by angle in the plane. Cube: rotation about the main
    diagonal (keeps central symmetry and the cyclic permutation, S6).
    An exact lattice start keeps all mirror symmetries during the solve and
    then has too few unknowns; the rotation breaks the mirrors.
    """
    centre = 0.5 * math.pi
    shifted = theta - centre
    if theta.shape[1] == 2:
        c = math.cos(angle)
        s = math.sin(angle)
        rot = np.array([[c, -s], [s, c]])
    else:
        rot = cg.rotation_around_main_diagonal(3, math.degrees(angle))
    return centre + shifted @ rot.T


def remove_corner_nodes(theta, count):
    """Remove count nodes nearest to the corners of [0, pi]^d.

    Nodes go in centrally symmetric pairs; an odd count removes the centre
    node first. Returns None if that is not possible.
    """
    centre = 0.5 * math.pi
    offset = theta - centre
    is_centre = np.all(np.abs(offset) < 1e-9, axis=1)
    keep = np.ones(len(theta), dtype=bool)
    if count % 2 == 1:
        if not np.any(is_centre):
            return None
        keep[is_centre] = False
        count -= 1
    corners = np.array(list(itertools.product((0.0, math.pi), repeat=theta.shape[1])))
    distance = np.min(np.linalg.norm(theta[:, None, :] - corners[None, :, :], axis=2), axis=1)
    distance = np.round(distance, 9)
    polar = np.round(np.arctan2(offset[:, 1], offset[:, 0]), 9)
    order = np.lexsort((polar, distance))
    removed = 0
    for index in order:
        if removed >= count:
            break
        if not keep[index] or is_centre[index]:
            continue
        mirror = np.argmin(np.linalg.norm(offset + offset[index], axis=1))
        keep[index] = False
        keep[mirror] = False
        removed += 2
    return theta[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--domain", choices=("square", "cube"), required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True, help="rows (planes) R per direction")
    parser.add_argument("--parity", choices=("even", "odd"), default="even")
    parser.add_argument(
        "--symmetry",
        default="central",
        choices=("none", "central", "mirror", "chiral", "demi", "full"),
    )
    parser.add_argument("--edge-ratio", type=float, default=EDGE_RATIO)
    parser.add_argument(
        "--extra",
        type=int,
        default=0,
        help="square: add this many nodes in the middle (centre, then dual sites)",
    )
    parser.add_argument(
        "--rotation",
        type=float,
        default=None,
        help="rotation in units of a / pi (a = boundary offset), default 0.25: "
        "the ends of the outer rows move by about a / 8",
    )
    parser.add_argument(
        "--remove",
        type=int,
        default=0,
        help="remove this many nodes nearest to the corners (pairs; odd: centre first)",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    dimension = 2 if args.domain == "square" else 3
    base_basis = cg.CubeBasis(dimension, args.degree)
    prepared = cg.prepare_symmetry(base_basis, args.symmetry)
    if prepared is None:
        cg.log_message(f"symmetry {args.symmetry} does not apply")
        return 1
    group_transforms, sym_basis = prepared
    theta, offset, others = lattice_theta(
        dimension, args.rows, args.parity, args.edge_ratio
    )
    if args.extra > 0:
        if dimension != 2:
            cg.log_message("--extra is only implemented for the square")
            return 1
        theta = add_centre_nodes(theta, others, args.extra)
    if args.remove > 0:
        theta = remove_corner_nodes(theta, args.remove)
        if theta is None:
            cg.log_message("--remove: odd count needs a centre node")
            return 1
    rotation = DEFAULT_ROTATION if args.rotation is None else args.rotation
    if rotation != 0.0:
        theta = rotate_theta(theta, rotation * offset / math.pi)
    coords = np.cos(theta)
    clustered = cg.cluster_points_into_orbits(coords, group_transforms, tol=1e-6)
    num_points = sum(orbit.size for orbit in clustered)
    if num_points != len(coords):
        cg.log_message(
            f"lattice is not invariant under {args.symmetry}: "
            f"{len(coords)} points, {num_points} in orbits"
        )
        return 1
    orbits = cg._initialize_cube_orbits_from_points(
        [orbit.initial_point for orbit in clustered], group_transforms
    )
    unknowns = sum(len(orbit.subspace_coords) + 1 for orbit in orbits)
    z_value = cg.counting_value("cube", dimension, args.degree)
    cg.log_message(
        f"{args.domain} n={args.degree} R={args.rows} parity={args.parity} "
        f"sym={args.symmetry}: N={num_points} (Z={z_value}) orbits={len(orbits)} "
        f"unknowns={unknowns} M_G={sym_basis.num_basis}"
    )
    if unknowns < sym_basis.num_basis:
        cg.log_message("too few unknowns for this symmetry")
        return 1
    if not cg.stratum_unknowns_suffice(sym_basis, orbits):
        cg.log_message("too few unknowns outside a symmetry stratum")
        return 1
    started = time.time()
    solution = cg.solve_from_single_start(sym_basis, orbits, verbose=args.verbose)
    elapsed = time.time() - started
    if solution is None:
        cg.log_message(f"no solution ({elapsed:.1f}s)")
        return 1
    command = ["python", "code/angle_lattice_start.py"] + [
        "--domain",
        args.domain,
        "--degree",
        str(args.degree),
        "--rows",
        str(args.rows),
        "--parity",
        args.parity,
        "--symmetry",
        args.symmetry,
    ]
    if args.remove > 0:
        command.extend(["--remove", str(args.remove)])
    if args.extra > 0:
        command.extend(["--extra", str(args.extra)])
    if args.rotation is not None:
        command.extend(["--rotation", repr(args.rotation)])
    if args.edge_ratio != EDGE_RATIO:
        command.extend(["--edge-ratio", repr(args.edge_ratio)])
    output_path, rule_id, monomial_err = cg.save_atlas_rule_json(
        args.out,
        "cube",
        dimension,
        args.degree,
        solution,
        args.symmetry,
        shlex.join(command),
    )
    cg.log_message(
        f"{'FOUND' if output_path else 'REJECTED'} {rule_id} ({solution.quality}) "
        f"N={len(solution.weights)} monom={monomial_err:.2e} "
        f"bdist={solution.boundary_distance:+.3e} ({elapsed:.1f}s) -> {output_path}"
    )
    return 0 if output_path else 1


if __name__ == "__main__":
    sys.exit(main())
