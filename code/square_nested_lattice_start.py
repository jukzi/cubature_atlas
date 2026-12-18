"""Square rules from the nested angle lattice R = 2^k - 1 (R = 3, 7, 15, 31, 63).

With theta = arccos(-x) the start is the checkerboard lattice (i h, j h), h = pi/(R+1),
i, j = 1..R, i + j even: corners occupied, edge distance exactly one row. The lattices of
R = 3, 7, 15, 31, ... are nested: all nodes of the previous one are nodes of the next one.
There is no turn, no shift and no random number. The solve is
cubature_generic.solve_from_single_start with the symmetry --symmetry (none, central, chiral
= C4, full = D4).

  python code/square_nested_lattice_start.py --degree 11 --rows 7 --symmetry full --out rules_out
"""
import argparse
import math
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import cubature_generic as cg


def lattice_start(rows):
    """Nodes in [-1, 1]^2: angles (i h, j h), h = pi / (rows + 1), i + j even, i, j = 1..rows."""
    h = math.pi / (rows + 1)
    th = np.array([(i * h, j * h) for i in range(1, rows + 1) for j in range(1, rows + 1) if (i + j) % 2 == 0])
    return -np.cos(th)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--rows", type=int, required=True, help="rows R of the lattice per direction")
    p.add_argument("--symmetry", choices=("none", "central", "chiral", "full"), default="full")
    p.add_argument("--out", default=None, help="output JSON file or existing directory")
    args = p.parse_args()

    points = lattice_start(args.rows)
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
    command = "python code/square_nested_lattice_start.py " + " ".join(sys.argv[1:])
    path, rule_id, err = cg.save_atlas_rule_json(
        args.out, "cube", 2, args.degree, solution, args.symmetry, command)
    print(f"{rule_id}: {solution.quality}, monomial error {err:.1e}, written to {path}")


if __name__ == "__main__":
    main()
