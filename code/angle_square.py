"""D4 closure of n by m angle checkerboards, both starting parities.

Run OPENBLAS_NUM_THREADS=1 python code/angle_square.py 4 --out /tmp/round4/square
The rectangular checkerboard itself need not have D4 symmetry. Complete each
seed under sign and coordinate permutations before releasing orbit parameters.
"""
import argparse
from itertools import permutations, product
from types import SimpleNamespace
import math
import sys
from pathlib import Path

import numpy as np
import cubature_generic as cg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import write_rule


def lattice(n, m, parity):
    def coordinate(i, rows):
        # Edge distance of 0.77 spacings as in square_lattice_start.
        return math.sin(math.pi * (i - (rows - 1) / 2) / (rows + 0.54))

    return [np.array(pair) for pair in sorted({
        tuple(sorted((abs(coordinate(i, n)), abs(coordinate(j, m)))))
        for i in range(n) for j in range(m) if (i + j) % 2 == parity
    })]


def orbit_points(pair):
    return sorted({(sx*x, sy*y) for x, y in permutations(pair)
                   for sx, sy in product((-1, 1), repeat=2)})


def weight_solve(reps, degree):
    """Fixed-orbit geodesic Gauss-Newton on square roots of orbit masses.

    Only the even symmetrized Legendre products survive the D4 average.
    With residual A(q*q)-b, J = 2 A diag(q), D²r[v,v] = 2 A(v*v).
    Solve in residual space to avoid any orbit-count squared matrix.
    """
    orbits = [orbit_points(pair) for pair in reps]
    sizes = np.array([len(orbit) for orbit in orbits])
    x, y = np.array(reps).T
    mass = sizes * np.sqrt((1 - x*x) * (1 - y*y))
    q = np.sqrt(mass / mass.sum())
    px, py = np.polynomial.legendre.legvander([x, y], degree)
    a = np.array([(px[:, i] * py[:, j] + px[:, j] * py[:, i])
                  * (math.sqrt((2*i+1)*(2*j+1)) / 2)
                  for i in range(0, degree+1, 2)
                  for j in range(0, min(i, degree-i)+1, 2)])
    target = np.zeros(len(a))
    target[0] = 1
    for _ in range(12):
        residual = a @ (q*q) - target
        if np.max(np.abs(residual)) < 2e-14:
            if min(q*q / sizes) <= 1e-12:
                return None
            return SimpleNamespace(quality="PI", nodes=np.vstack(orbits),
                                   weights=np.repeat(q*q / sizes, sizes))
        jac = 2 * a * q
        gram = jac @ jac.T
        gram.flat[::len(gram)+1] += 1e-12
        v = -jac.T @ np.linalg.solve(gram, residual)
        correction = -jac.T @ np.linalg.solve(gram, a @ (v*v))
        step = v + correction
        for _ in range(10):
            trial = q + step
            if min(trial) > 0 and np.linalg.norm(a @ (trial*trial) - target) < np.linalg.norm(residual):
                q = trial
                break
            step *= 0.5
        else:
            return None
    return None


def search(n, max_degree):
    group = cg.build_symmetry_group("cube", 2, "full")
    best = {}
    for m in (n, n + 1):
        for parity in (0, 1):
            reps = lattice(n, m, parity)
            if not reps:
                print(n, m, parity, "empty checkerboard")
                continue
            fixed = n > 4
            if fixed:
                unknowns = len(reps)
                size = sum(len(orbit_points(pair)) for pair in reps)
            else:
                orbits = cg._initialize_cube_orbits_from_points(reps, group)
                unknowns = sum(o.num_unknowns for o in orbits)
                size = sum(o.size for o in orbits)
            # Even powers x^(2i) y^(2j), i >= j; odd degrees come for free.
            k = 0
            while sum(i // 2 + 1 for i in range(k + 2)) <= unknowns:
                k += 1
            k = min(k, (max_degree - 1) // 2)
            for degree in range(2 * k + 1, 0, -2):
                if fixed:
                    sol = weight_solve(reps, degree)
                else:
                    basis = cg.SymmetricBasis(cg.CubeBasis(2, degree), "full", group)
                    result = cg.solve_from_single_start(basis, orbits)
                    sol = result[0] if isinstance(result, tuple) else result
                print(n, m, parity, degree, size,
                      sol.quality if sol is not None else "failed", flush=True)
                if sol is None or sol.quality != "PI":
                    continue
                count = len(sol.nodes)
                err = cg.compute_monomial_residual("cube", 2, degree, sol.nodes, 4 * sol.weights)
                if err > cg.RES_TOL:
                    continue
                if degree not in best or count < best[degree]["points"]:
                    ident = f"CA-C2-{degree:02d}-{count}-PI-SYM"
                    best[degree] = dict(
                        id=ident, family="fully_symmetric", domain="square", dimension=2,
                        degree=degree, points=count, quality="PI", origin="found",
                        method=f"D4 closure of {n} x {m} angle checkerboard, parity {parity}. "
                               f"{'Fixed nodes, orbit masses only' if fixed else 'Free orbits'}. "
                               "Geodesic-accelerated damped Gauss-Newton with analytic derivatives.",
                        author="OpenAI Codex (AI-assisted)",
                        reproduce=dict(script="code/angle_square.py", seed=None,
                                       command=f"OPENBLAS_NUM_THREADS=1 python code/angle_square.py {n} --max-degree {max_degree} --out ."),
                        status="numerical", residual_reported=float(err),
                        nodes=sol.nodes.tolist(), weights=(4 * sol.weights).tolist())
                break
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-degree", type=int, default=99,
                        help="odd degree cap for bounded runs; n > 4 optimizes weights only")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("n must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    for rule in search(args.n, args.max_degree).values():
        write_rule(args.out / (rule["id"] + ".json"), rule)
