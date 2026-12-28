"""Find (degree, symmetry) pairs whose single start needs no correction, and solve them.

Instead of searching a given degree, this program enumerates every degree
1..--max-degree and every symmetry group G of code/cubature_generic.py. For
each pair it takes the node count N_G of the single start (plan_single_start,
the same N as `cubature_generic.py --single-start`) and builds the default
start (ladder step 0). A pair is favorable if this start reaches N_G without
any correction, so its points are an evenly spread lattice pattern:

- square, C4, C2 and no symmetry (angle lattice in theta = arccos(-x)): the
  rotated checkerboard lattice with spacing pi / sqrt(2 N) has exactly N_G
  points inside; no orbit is added in a gap or on a line and none is removed
  at the corners;
- cube lattice pool (square D4 and the diagonal group, cube Oh, Td, O and the
  central lattice start in 3D): the chosen orbits are the innermost ones of
  the candidate list without a gap, and the cut falls between two shells of
  the sort radius (a complete outer shell, no corner points left out);
- simplex lattice pool (triangle and tetrahedron with the rotation group or
  the full group): the start uses the whole barycentric lattice of the
  primary level, no orbit is left out and none is taken from another level.

Starts drawn from Halton points (mirror groups, the central and unsymmetric
groups on the simplex, no symmetry on the 3D cube) have no lattice and are
listed as such.

With --solve every favorable pair is solved from that one start (as with
--single-start, only this group, max_starts = 1); --solve-unfavorable also
solves the other pairs that have a lattice start, for a comparison of the
success rates. Each result is compared with the counting value Z and with
the smallest PI and PO node counts of the atlas (rules/). Everything is
deterministic: no --points, no --seed, no random numbers. The rule of a
pair is the one of `cubature_generic.py --symmetry G --single-start` (same
N_G, same start), which writes it in atlas format.

Example:
    python code/favorable_pairs.py --domain cube --dim 2 --max-degree 100 \\
        --solve --solve-max-degree 60 --jobs 4 --out favorable-C2.json
"""

import argparse
import glob
import json
import multiprocessing
import os
import shlex
import sys
import time
import types

for _blas_env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_env_var, "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import cubature_generic as cg  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# relative gap between two sort radii that separates two shells of the pool
SHELL_GAP = 1e-6


def make_base_basis(domain, dimension, degree):
    """Orthonormal basis of the domain for the degree."""
    if domain == "cube":
        return cg.CubeBasis(dimension, degree)
    return cg.SimplexBasis(dimension, degree)


def _cycle_series(cycles, degree):
    """Power series up to t^degree of prod over cycles (length l, sign s) of 1 / (1 - s t^l)."""
    series = [0] * (degree + 1)
    series[0] = 1
    for length, sign in cycles:
        # multiply by 1 / (1 - sign t^length): a[k] += sign * a[k - length]
        for k in range(length, degree + 1):
            series[k] += sign * series[k - length]
    return series


def invariant_count(domain, dimension, degree, group_transforms):
    """M_G, the number of G-invariant polynomials of degree <= n, by Molien's formula.

    Cube: every g is a signed permutation, det(I - t g) = prod over its cycles of
    (1 - s t^l) with s the product of the signs in the cycle; M_G is the mean over g
    of the sum of the coefficients up to t^n. Simplex: g permutes the d + 1
    barycentric coordinates, P_n is isomorphic (as a G-module) to the homogeneous
    polynomials of degree n in them, and M_G is the mean coefficient of t^n of
    prod over the cycles of 1 / (1 - t^l). Exact integers, no basis needed.
    """
    total = 0
    for transform in group_transforms:
        if domain == "cube":
            linear = np.rint(transform.linear).astype(int)
            image = [int(np.flatnonzero(linear[:, column])[0]) for column in range(dimension)]
            sign = [int(linear[image[column], column]) for column in range(dimension)]
            seen = [False] * dimension
            cycles = []
            for start in range(dimension):
                if seen[start]:
                    continue
                length = 0
                product = 1
                position = start
                while not seen[position]:
                    seen[position] = True
                    product *= sign[position]
                    position = image[position]
                    length += 1
                cycles.append((length, product))
            series = _cycle_series(cycles, degree)
            total += sum(series)
        else:
            vertices = [np.zeros(dimension)] + [np.eye(dimension)[axis] for axis in range(dimension)]
            perm = []
            for vertex in vertices:
                moved = transform.linear @ vertex + transform.translation
                perm.append(int(np.argmin([np.abs(moved - other).max() for other in vertices])))
            seen = [False] * (dimension + 1)
            cycles = []
            for start in range(dimension + 1):
                if seen[start]:
                    continue
                length = 0
                position = start
                while not seen[position]:
                    seen[position] = True
                    position = perm[position]
                    length += 1
                cycles.append((length, 1))
            total += _cycle_series(cycles, degree)[degree]
    if total % len(group_transforms) != 0:
        raise ValueError("Molien count is not an integer")
    return total // len(group_transforms)


def classify_start(record, num_points):
    """(favorable, start kind, note) from the corrections noted by the start builder."""
    path = record.get("path")
    if path == "square_angle_lattice":
        lattice_points = record["lattice_points"]
        if lattice_points == num_points:
            return True, path, f"lattice {lattice_points} = N"
        if lattice_points < num_points:
            return False, path, f"lattice {lattice_points}: {num_points - lattice_points} filled"
        return False, path, f"lattice {lattice_points}: {lattice_points - num_points} removed"
    if path == "cube_lattice_pool":
        ranks = record.get("selected_ranks", [])
        radii = record["candidate_radii"]
        count = len(ranks)
        if ranks and ranks[0] == 1 and radii[0] == 0.0:
            # the centre is a lattice point of every pool; like the parity of the
            # angle lattice, an even N leaves it out, which is no correction
            ranks = [0] + ranks
            count += 1
        if ranks != list(range(count)):
            return False, path, "orbits skipped in the pool"
        if count < len(radii):
            last = radii[count - 1]
            following = radii[count]
            if following <= last + SHELL_GAP * max(1.0, abs(last)):
                return False, path, "outer shell incomplete"
        return True, path, f"{count} innermost orbits, complete shells"
    if path == "simplex_lattice_pool":
        ranks = record.get("selected_ranks", [])
        primary = record["primary_orbits"]
        if ranks == list(range(primary)):
            return True, path, f"whole level-{record['primary_level']} lattice"
        return False, path, (
            f"level {record['primary_level']} has {record['primary_points']} points, "
            f"{len(ranks)} of its/other orbits used"
        )
    if path == "simplex_concentric_shells":
        return None, path, "selects from multiple lattice levels"
    return None, "halton", "no lattice start"


def atlas_best_counts(domain, dimension):
    """Smallest node count of the atlas per degree, for PI and for PO rules."""
    atlas_domain, _ = cg.get_atlas_domain_info(domain, dimension)
    best = {"PI": {}, "PO": {}}
    sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))
    from rule_paths import domain_rule_files
    for path in domain_rule_files(os.path.join(REPO_ROOT, "rules"), atlas_domain):
        with open(path, encoding="utf-8") as handle:
            rule = json.load(handle)
        quality = rule.get("quality")
        if quality not in best:
            continue
        degree = int(rule["degree"])
        points = int(rule["points"])
        current = best[quality].get(degree)
        if current is None or points < current:
            best[quality][degree] = points
    # a PI rule is also a PO rule
    for degree, points in best["PI"].items():
        current = best["PO"].get(degree)
        if current is None or points < current:
            best["PO"][degree] = points
    return best


def enumerate_degree(task):
    """All pairs (degree, symmetry) of one degree with N_G and the start class."""
    domain, dimension, degree = task
    cg.log_message = lambda message: None
    base_basis = make_base_basis(domain, dimension, degree)
    symmetries = cg.get_symmetry_schedule(domain, dimension, degree)
    plan = cg.plan_single_start(base_basis, symmetries, None)
    z_value = cg.counting_value(domain, dimension, degree)
    pairs = []
    for num_points, _, symmetry_name, prepared in plan:
        group_transforms, sym_basis = prepared
        cg.START_CORRECTIONS = {}
        orbits, _ = cg.build_ladder_start(
            base_basis, symmetry_name, group_transforms, sym_basis, num_points, 0
        )
        record = cg.START_CORRECTIONS
        cg.START_CORRECTIONS = None
        if orbits is None:
            favorable, kind, note = False, record.get("path", "none"), "no default start"
        else:
            favorable, kind, note = classify_start(record, num_points)
            if favorable and not cg.stratum_unknowns_suffice(sym_basis, orbits):
                favorable, note = False, note + ", stratum test fails"
        pairs.append(
            {
                "degree": degree,
                "symmetry": symmetry_name,
                "group_order": int(sym_basis.group_order),
                "M_G": int(sym_basis.num_basis),
                "N": int(num_points),
                "Z": int(z_value),
                "start": kind,
                "favorable": favorable,
                "note": note,
            }
        )
    return pairs


def _prefix_count_fits(record, num_points, min_unknowns):
    """True if the innermost orbits of the recorded pool give exactly num_points nodes.

    Cube pool: a gap-free prefix (without the centre for an even count, as in the
    orbit selection) ending at a complete shell, with at least min_unknowns
    unknowns. Simplex pool: the whole primary lattice.
    """
    if record.get("path") == "simplex_lattice_pool":
        return (
            record["primary_points"] == num_points
            and record["primary_unknowns"] >= min_unknowns
        )
    sizes = record["candidate_sizes"]
    unknowns = record["candidate_unknowns"]
    radii = record["candidate_radii"]
    first = 0
    if sizes and sizes[0] % 2 == 1 and num_points % 2 == 0 and all(size % 2 == 0 for size in sizes[1:]):
        first = 1
    points = 0
    unknown_sum = 0
    for index in range(first, len(sizes)):
        points += sizes[index]
        unknown_sum += unknowns[index]
        if points == num_points:
            if unknown_sum < min_unknowns:
                return False
            if index + 1 < len(radii):
                return radii[index + 1] > radii[index] + SHELL_GAP * max(1.0, abs(radii[index]))
            return True
        if points > num_points:
            return False
    return False


def _max_unknowns_by_count(record, max_points):
    """Largest number of unknowns of a subset of the pool with exactly c points, c = 0..max_points.

    Bounded knapsack over the orbit types (size, unknowns) of the recorded pool
    (binary splitting of the multiplicities); -1 marks counts that cannot be met.
    """
    counts = {}
    for size, unknowns in zip(record["candidate_sizes"], record["candidate_unknowns"]):
        counts[(size, unknowns)] = counts.get((size, unknowns), 0) + 1
    best = np.full(max_points + 1, -1, dtype=np.int64)
    best[0] = 0
    for (size, unknowns), count in sorted(counts.items()):
        multiplicity = 1
        while count > 0:
            take = min(multiplicity, count)
            count -= take
            multiplicity *= 2
            step = size * take
            if step > max_points:
                continue
            shifted = np.full(max_points + 1, -1, dtype=np.int64)
            source = best[: max_points + 1 - step]
            shifted[step:] = np.where(source >= 0, source + unknowns * take, -1)
            best = np.maximum(best, shifted)
    return best


def fast_enumerate_degree(task):
    """Like enumerate_degree, but without the basis and without the orbit selection DP.

    M_G comes from Molien's formula and N is the counting estimate max(lower
    bound, ceil(|G| M_G / (d + 1))) itself (on the square C4, C2, C1 at most Z,
    as in plan_single_start); the start is built only if its candidate pool has
    a gap-free set of innermost orbits with exactly N nodes, so the result is the
    same as enumerate_degree whenever N_G equals this estimate (N_G is larger
    only if the estimate has no start at all).
    """
    domain, dimension, degree = task
    cg.log_message = lambda message: None
    z_value = cg.counting_value(domain, dimension, degree)
    lower_bound = cg.point_count_lower_bound(domain, dimension, degree)
    base_basis = types.SimpleNamespace(domain=domain, dimension=dimension, degree=degree)
    pairs = []
    for symmetry_name in cg.get_symmetry_schedule(domain, dimension, degree):
        group_transforms = cg.build_symmetry_group(domain, dimension, symmetry_name)
        if group_transforms is None:
            continue
        num_basis = invariant_count(domain, dimension, degree, group_transforms)
        group_order = len(group_transforms)
        num_points = max(lower_bound, -(-group_order * num_basis // (dimension + 1)))
        if domain == "cube" and dimension == 2 and symmetry_name in ("chiral", "central", "none"):
            num_points = max(lower_bound, min(num_points, z_value))
        sym_basis = types.SimpleNamespace(
            base_basis=base_basis,
            num_basis=num_basis,
            group_transforms=group_transforms,
            group_order=group_order,
            symmetry_name=symmetry_name,
        )
        halton_start = cg.is_low_order_cloud_group(base_basis, symmetry_name) and not (
            (domain == "cube" and dimension == 2 and symmetry_name in ("central", "none"))
            or (domain == "cube" and dimension >= 3 and symmetry_name == "central")
        )
        if halton_start:
            pairs.append(
                {
                    "degree": degree,
                    "symmetry": symmetry_name,
                    "group_order": int(group_order),
                    "M_G": int(num_basis),
                    "N": int(num_points),
                    "Z": int(z_value),
                    "start": "halton",
                    "favorable": None,
                    "note": "no lattice start",
                    "fast": True,
                }
            )
            continue
        cg.START_CORRECTIONS = {"pool_only": True}
        orbits, _ = cg.build_ladder_start(
            base_basis, symmetry_name, group_transforms, sym_basis, num_points, 0
        )
        record = cg.START_CORRECTIONS
        cg.START_CORRECTIONS = None
        path = record.get("path")
        if path in ("cube_lattice_pool", "simplex_lattice_pool"):
            # the first N >= estimate for which the pool can carry M_G unknowns
            # (necessary for a start; plan_single_start would skip the others)
            window = max(8, z_value // 4)
            reachable = _max_unknowns_by_count(record, num_points + window)
            candidate = num_points
            while candidate <= num_points + window and reachable[candidate] < num_basis:
                candidate += 1
            if candidate <= num_points + window and candidate != num_points:
                num_points = candidate
                cg.START_CORRECTIONS = {"pool_only": True}
                cg.build_ladder_start(
                    base_basis, symmetry_name, group_transforms, sym_basis, num_points, 0
                )
                record = cg.START_CORRECTIONS
                cg.START_CORRECTIONS = None
        if path in ("cube_lattice_pool", "simplex_lattice_pool"):
            favorable = False
            note = "no gap-free innermost orbit set with N nodes"
            if path == "cube_lattice_pool" and sum(record["candidate_sizes"]) < num_points:
                note = "lattice pool has fewer than N points"
            if path == "simplex_lattice_pool" and record["primary_points"] < num_points:
                note = "primary lattice has fewer than N points"
            if _prefix_count_fits(record, num_points, num_basis):
                cg.START_CORRECTIONS = {}
                orbits, _ = cg.build_ladder_start(
                    base_basis, symmetry_name, group_transforms, sym_basis, num_points, 0
                )
                record = cg.START_CORRECTIONS
                cg.START_CORRECTIONS = None
                if orbits is None:
                    note = "no default start"
                else:
                    favorable, path, note = classify_start(record, num_points)
                    if favorable and not cg.stratum_unknowns_suffice(sym_basis, orbits):
                        favorable, note = False, note + ", stratum test fails"
        elif path in ("square_angle_lattice", "simplex_concentric_shells"):
            favorable, path, note = classify_start(record, num_points)
        else:
            favorable, path, note = None, "halton", "no lattice start"
        pairs.append(
            {
                "degree": degree,
                "symmetry": symmetry_name,
                "group_order": int(group_order),
                "M_G": int(num_basis),
                "N": int(num_points),
                "Z": int(z_value),
                "start": path,
                "favorable": favorable,
                "note": note,
                "fast": True,
            }
        )
    return pairs


def solve_pair(task):
    """Solve one pair from its single default start; returns the result record."""
    domain, dimension, degree, symmetry_name, num_points = task
    cg.log_message = lambda message: None
    started = time.time()
    base_basis = make_base_basis(domain, dimension, degree)
    prepared = cg.prepare_symmetry(base_basis, symmetry_name)
    outcome = cg.solve_for_symmetry(
        base_basis,
        symmetry_name,
        num_points,
        seed=None,
        verbose=False,
        prepared=prepared,
        max_starts=1,
    )
    elapsed = time.time() - started
    result = {"quality": None, "seconds": round(elapsed, 2)}
    if outcome is None:
        return result
    solution = outcome[0]
    result["quality"] = solution.quality
    result["points"] = int(len(solution.weights))
    result["moment_residual"] = float(solution.moment_residual)
    result["boundary_distance"] = float(solution.boundary_distance)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", choices=("simplex", "cube"), default="cube")
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--min-degree", type=int, default=1)
    parser.add_argument("--max-degree", type=int, default=100, help="largest degree (default: 100)")
    parser.add_argument("--solve", action="store_true", help="solve every favorable pair from its single start")
    parser.add_argument(
        "--solve-unfavorable",
        action="store_true",
        help="also solve the pairs with a lattice start that needs a correction (comparison)",
    )
    parser.add_argument(
        "--compare-max-degree",
        type=int,
        default=None,
        help="with --solve-unfavorable: solve those pairs only up to this degree "
        "(default: --solve-max-degree)",
    )
    parser.add_argument(
        "--solve-max-degree",
        type=int,
        default=None,
        help="solve only pairs up to this degree (default: --max-degree)",
    )
    parser.add_argument("--jobs", type=int, default=1, help="parallel processes (default: 1)")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="M_G by Molien's formula and N = counting estimate, no orbit selection DP "
        "unless the pool fits (for high degrees, see fast_enumerate_degree)",
    )
    parser.add_argument("--out", required=True, help="JSON file with all pairs and results")
    args = parser.parse_args()

    started = time.time()
    command = "python code/favorable_pairs.py " + shlex.join(sys.argv[1:])
    degrees = range(args.min_degree, args.max_degree + 1)
    tasks = [(args.domain, args.dim, degree) for degree in degrees]
    with multiprocessing.Pool(max(1, args.jobs)) as pool:
        enumerate_function = fast_enumerate_degree if args.fast else enumerate_degree
        pairs = []
        for block in pool.imap(enumerate_function, tasks, chunksize=1):
            pairs.extend(block)
            print(f"degree {block[0]['degree'] if block else '?'} enumerated", flush=True)
    enumerate_seconds = time.time() - started
    print(f"{len(pairs)} pairs enumerated in {enumerate_seconds:.1f} s", flush=True)

    atlas = atlas_best_counts(args.domain, args.dim)
    for pair in pairs:
        pair["atlas_PI"] = atlas["PI"].get(pair["degree"])
        pair["atlas_PO"] = atlas["PO"].get(pair["degree"])

    solve_limit = args.solve_max_degree if args.solve_max_degree is not None else args.max_degree
    compare_limit = args.compare_max_degree if args.compare_max_degree is not None else solve_limit
    to_solve = []
    if args.solve:
        for index, pair in enumerate(pairs):
            if pair["degree"] > solve_limit:
                continue
            if pair["favorable"]:
                to_solve.append(index)
            elif args.solve_unfavorable and pair["favorable"] is False and pair["degree"] <= compare_limit:
                to_solve.append(index)
    # large cells last, so that the small ones are done first
    to_solve.sort(key=lambda index: (pairs[index]["N"], pairs[index]["degree"]))
    solve_tasks = []
    for index in to_solve:
        pair = pairs[index]
        solve_tasks.append((args.domain, args.dim, pair["degree"], pair["symmetry"], pair["N"]))

    record = {
        "domain": args.domain,
        "dimension": args.dim,
        "command": command,
        "pairs": pairs,
    }

    def write_record():
        record["seconds"] = round(time.time() - started, 1)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=1)
            handle.write("\n")

    write_record()
    if solve_tasks:
        with multiprocessing.Pool(max(1, args.jobs)) as pool:
            for index, result in zip(to_solve, pool.imap(solve_pair, solve_tasks, chunksize=1)):
                pair = pairs[index]
                pair["result"] = result
                print(
                    f"degree {pair['degree']:3d} {pair['symmetry']:8s} N={pair['N']:5d} "
                    f"Z={pair['Z']:5d} fav={pair['favorable']} -> {result['quality']} "
                    f"{result.get('points', '')} atlas PI={pair['atlas_PI']} "
                    f"({result['seconds']:.1f} s)",
                    flush=True,
                )
                write_record()
    write_record()
    print(f"wrote {args.out} ({time.time() - started:.1f} s)")


if __name__ == "__main__":
    main()
