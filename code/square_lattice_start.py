"""Square rules from a cold start on the perfect angle lattice (site: square, tab "Construction").

With theta = arccos(-x) the start is a checkerboard lattice of R rows per direction in
[0, pi]^2 with an edge distance of 0.77 rows, turned about the centre so that a corner
moves by --turn rows. The turn keeps the half turn (--symmetry central, for odd degrees).
For even degrees (--symmetry none) the lattice is also shifted by --shift rows in x,
fading to zero at the boundary, which breaks the half turn. The solve is
cubature_generic.solve_from_single_start. There is no random number in the start.

  python code/square_lattice_start.py --degree 76 --rows 45 --lattice odd --shift 0.25 --out rules_out
  python code/square_lattice_start.py --degree 107 --rows 63 --lattice odd --symmetry central --out rules_out
"""
import argparse
import math
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import cubature_generic as cg


def lattice_start(rows, lattice, turn, shift):
    """Start nodes in [-1, 1]^2. lattice "even" takes the class of the corner, "odd" the other one."""
    g = math.pi / (rows - 1 + 2 * 0.77)  # row spacing
    a = 0.77 * g
    th = np.array([(a + i * g, a + j * g) for i in range(rows) for j in range(rows)
                   if ((i + j) % 2 == 0) == (lattice == "even")])
    angle = turn * g / ((math.pi / 2 - a) * math.sqrt(2))
    c, s = math.cos(angle), math.sin(angle)
    th = (th - math.pi / 2) @ np.array([[c, s], [-s, c]]) + math.pi / 2
    th[:, 0] += shift * g * np.minimum(th[:, 0], math.pi - th[:, 0]) / (math.pi / 2)
    if not (th.min() > 0 and th.max() < math.pi):
        raise ValueError("the turned or shifted lattice leaves the square")
    return -np.cos(th)


def drop_corners(points, nodes):
    """Keep the nodes farthest from the corners (angle space); half-turn pairs are dropped together."""
    th = np.arccos(np.clip(-points, -1, 1))
    corner = np.min([np.hypot(th[:, 0] - a, th[:, 1] - b) for a in (0, math.pi) for b in (0, math.pi)], axis=0)
    order = np.argsort(np.round(corner, 9), kind="stable")
    return points[np.sort(order[len(points) - nodes:])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--rows", type=int, required=True, help="rows R of the lattice per direction")
    p.add_argument("--lattice", choices=("even", "odd"), default="even")
    p.add_argument("--turn", type=float, default=0.19)
    p.add_argument("--shift", type=float, default=0.0)
    p.add_argument("--symmetry", choices=("none", "central", "full"), default="none")
    p.add_argument("--nodes", type=int, default=0,
                   help="start with this many nodes: the lattice without its nodes nearest to the corners")
    p.add_argument("--out", default=None, help="output JSON file or existing directory")
    args = p.parse_args()

    if args.symmetry == "full":
        # the unturned, unshifted checkerboard keeps the whole square group (D4)
        args.turn = args.shift = 0.0
    points = lattice_start(args.rows, args.lattice, args.turn, args.shift)
    if args.nodes:
        points = drop_corners(points, args.nodes)
    group = cg.build_symmetry_group("cube", 2, args.symmetry)
    basis = cg.SymmetricBasis(cg.CubeBasis(2, args.degree), args.symmetry, group)
    if args.symmetry == "none":
        reps = list(points)
    else:
        reps = [o.initial_point for o in cg.cluster_points_into_orbits(points, group, tol=1e-6)]
    orbits = cg._initialize_cube_orbits_from_points(reps, group)
    if sum(o.size for o in orbits) != len(points):
        raise ValueError("the start is not invariant under the group")
    out = cg.solve_from_single_start(basis, orbits, verbose=True)
    solution = out[0] if isinstance(out, tuple) else out
    if solution is None:
        print("no rule found")
        sys.exit(1)
    command = "python code/square_lattice_start.py " + " ".join(sys.argv[1:])
    path, rule_id, err = cg.save_atlas_rule_json(
        args.out, "cube", 2, args.degree, solution, args.symmetry, command)
    print(f"{rule_id}: {solution.quality}, monomial error {err:.1e}, written to {path}")


if __name__ == "__main__":
    main()
