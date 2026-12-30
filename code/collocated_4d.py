"""Minimise 4D collocated support on a symmetric candidate grid."""

import argparse
import itertools
import math
import shlex
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import coo_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import boundary_check as bc
from rule_io import load_rule, write_rule


def grid(box, n, lobatto=False):
    """Enumerate whole signed/permuted box or barycentric simplex orbits."""
    if box:
        # Standard Lobatto points use order ceil((n+3)/2). The wider grid
        # adds one extra Lobatto point and two interior Gauss abscissae.
        degree = (n+2)//2 if lobatto else (n+2)//2+1
        roots = np.polynomial.legendre.Legendre.basis(degree).deriv().roots()
        values = {0., 1.} if lobatto else {0., 1., 1/math.sqrt(3), math.sqrt(3/5)}
        values.update(float(x) for x in roots if x > 1e-10)
        seeds = itertools.combinations_with_replacement(sorted(values), 4)
    else:
        seeds = sorted({tuple(v/m for v in x)
                        for m in range(1, max(7, 2*n+2)+1)
                        for x in itertools.combinations_with_replacement(range(m+1), 5)
                        if sum(x) == m})
    for seed in seeds:
        points = sorted(set(itertools.permutations(seed)))
        if box:
            points = [p for row in points for p in itertools.product(
                *((-x, x) if x else (0.,) for x in row))]
        yield np.array(points)


def matrix(orbits, box, k, degree):
    """One mean per orbit and monomial partition on a representative k-face."""
    width = k if box else k+1
    powers = itertools.combinations_with_replacement(range(degree+1), width)
    if box:
        powers = [tuple(2*i for i in p) for p in powers if 2*sum(p) <= degree]
        means = [1/math.prod(i+1 for i in p) for p in powers]
    else:
        # Homogeneous barycentric monomials span all lower degrees as well.
        powers = [p for p in powers if sum(p) == degree]
        means = [math.factorial(k)*math.prod(math.factorial(i) for i in p)
                 / math.factorial(k+degree) for p in powers]
    indices = []
    columns = []
    for j, points in enumerate(orbits):
        face = points[np.all(points[:, width:] == int(box), axis=1), :width]
        if len(face):
            indices.append(j)
            columns.append([np.prod(face**p, axis=1).mean() for p in powers])
    return np.array(indices), np.array(columns).T / np.array(means)[:, None]


def balance(A, masses, sizes):
    """Move toward the least-L2 node weights while retaining positive orbit masses."""
    masses = masses + np.linalg.lstsq(A, 1-A@masses, rcond=None)[0]
    scale = np.sqrt(sizes)
    target = scale * np.linalg.lstsq(A*scale, np.ones(len(A)), rcond=None)[0]
    step = 1.
    for mass, goal in zip(masses, target):
        if goal <= 0 < mass:
            step = min(step, 0.95 * mass / (mass-goal))
    return masses + step*(target-masses)


def orbit_key(point, box):
    """Identify a grid orbit independently of permutations and sign changes."""
    if box:
        coords = np.abs(point)
    else:
        coords = [*point, 1-sum(point)]
    return tuple(sorted(round(value, 10) for value in coords))


def search(domain, n, recursive, lobatto=False, sparse=False, support=None, *, orbit_floor=None, seconds=None):
    """Share binary orbit selectors across the volume and every required trace."""
    minimum = (1e-6 if lobatto else 1e-4) if orbit_floor is None else orbit_floor
    limit = (30 if n >= 7 else 8) if seconds is None else seconds
    if not 0 < minimum <= 1 or not 0 < limit < math.inf:
        raise ValueError("Expected an orbit floor in (0,1] and positive finite seconds")
    box = domain == "tesseract"
    orbits = list(grid(box, n, lobatto))
    if support is not None:
        # Once lower-dimensional trace constraints are dropped, whole orbits
        # of the recursive fit may disappear while all facets remain exact.
        keys = {orbit_key(row, box) for row in support}
        orbits = [o for o in orbits if orbit_key(o[0, :4], box) in keys]
    sizes = [len(o) for o in orbits]
    count = len(orbits)
    d = bc.facet_degree(domain, n)
    degrees = [n, d]
    if recursive:
        degrees.extend([d, bc.edge_degree(d), 0])
    blocks = [matrix(orbits, box, 4-i, order) for i, order in enumerate(degrees)]
    if any(len(indices) == 0 for indices, _ in blocks):
        return None
    total = count + sum(len(indices) for indices, _ in blocks)
    constraints = []
    start = count
    for indices, moments in blocks:
        stop = start + len(indices)
        rows = np.zeros((len(moments), total))
        rows[:, start:stop] = moments
        constraints.append(LinearConstraint(rows, 1, 1))
        # Nonzero orbit masses must be strictly positive on every incident face.
        mask = np.arange(len(indices))
        link = coo_matrix((np.tile([1., -1.], len(indices)),
                           (np.repeat(mask, 2), np.column_stack((mask+start, indices)).ravel())),
                          shape=(len(indices), total))
        constraints.append(LinearConstraint(link, -1+minimum, 0))
        start = stop
    objective = np.r_[sizes, np.zeros(total-count)]
    upper = np.ones(total)
    if sparse:
        # Restrict the integer solve to the union of active LP trace supports.
        # Each retained orbit must still carry positive mass on every trace.
        relaxed = milp(objective, bounds=(0, 1), constraints=constraints)
        if relaxed.x is None:
            return None
        upper[:count] = relaxed.x[:count] > 1e-10
    result = milp(objective, integrality=np.arange(total) < count, bounds=(0, upper),
                  constraints=constraints, options={"time_limit": limit})
    if result.x is None:
        return None
    keep = result.x[:count] > 0.5
    volume = 16 if box else 1/24
    selected = [o[:, :4] for o, use in zip(orbits, keep) if use]
    masses = result.x[count:2*count][keep]
    A = blocks[0][1][:, keep]
    masses = balance(A, masses, [len(o) for o in selected])
    if min(masses) <= 0 or np.max(abs(A@masses-1)) > 1e-12:
        return None
    nodes = np.vstack(selected)
    weights = np.concatenate([np.full(len(o), volume*w/len(o)) for o, w in zip(selected, masses)])
    check = bc.is_recursive if recursive else bc.is_boundary_collocated
    if check(domain, nodes, weights, n, "full"):
        return nodes, weights


def record_source(rule, source, path):
    """Keep the original search recipe and identify the support reduction."""
    rule["method"] = f"Refit a subset of the grid orbits in {source['id']}. " + source["method"]
    previous = source.get("reproduce") or {}
    recipe = rule["reproduce"]
    recipe["seed"] = previous.get("seed")
    recipe["command"] += " --support " + shlex.quote(path.as_posix())
    if previous.get("command"):
        recipe["command"] = previous["command"] + " && " + recipe["command"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["pentatope", "tesseract"])
    parser.add_argument("--degree", type=int, required=True, choices=range(1, 12))
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--lobatto", action="store_true", help="use the smallest Lobatto grid with the origin on boxes")
    parser.add_argument("--sparse", action="store_true", help="preselect orbits by linear programming")
    parser.add_argument("--orbit-floor", type=float, help="minimum selected orbit mass during integer selection")
    parser.add_argument("--seconds", type=float, help="time limit for the integer solve")
    parser.add_argument("--recursive-start", action="store_true",
                        help="fit recursive traces first, then reduce to ordinary facet collocation")
    parser.add_argument("--support", type=Path,
                        help="limit the candidate grid to orbits present in an existing rule")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    domain = args.domain
    degree = args.degree
    if args.lobatto and domain != "tesseract":
        parser.error("--lobatto applies only to tesseracts")
    support = None
    if args.support:
        if args.recursive_start or args.sparse:
            parser.error("--support replaces --recursive-start and --sparse")
        source = load_rule(args.support)
        if source["domain"] != domain:
            parser.error("support rule belongs to a different domain")
        support = source["nodes"]
    if args.recursive_start:
        if args.recursive:
            parser.error("--recursive-start produces a nonrecursive rule")
        start = search(domain, degree, True, args.lobatto, args.sparse,
                       orbit_floor=args.orbit_floor, seconds=args.seconds)
        if start is None:
            print("No positive recursive support found.")
            return
        support = start[0]
    result = search(domain, degree, args.recursive, args.lobatto,
                    args.sparse and support is None, support,
                    orbit_floor=args.orbit_floor, seconds=args.seconds)
    if result is None:
        print("No positive support found on this grid.")
        return
    nodes, weights = result
    tag = "SBR" if args.recursive else "SBP"
    family = "boundary_collocated_recursive" if args.recursive else "boundary_collocated"
    symbol = "T4" if domain == "pentatope" else "C4"
    ident = f"CA-{symbol}-{degree:02d}-{len(nodes)}-PI-{tag}"
    script = "code/collocated_4d.py"
    command = f"python {script} {domain} --degree {degree}"
    if args.recursive:
        command += " --recursive"
    if args.lobatto:
        command += " --lobatto"
    if args.sparse:
        command += " --sparse"
    if args.orbit_floor is not None:
        command += f" --orbit-floor {args.orbit_floor}"
    if args.seconds is not None:
        command += f" --seconds {args.seconds}"
    if args.recursive_start:
        command += " --recursive-start"
    rule = dict(id=ident, domain=domain, family=family, degree=degree, dimension=4,
                points=len(nodes), quality="PI", origin="found", symmetry="full",
                status="proposed", nodes=nodes.tolist(), weights=weights.tolist(),
                method="Mixed-integer orbit selection with independent positive trace weights.",
                reproduce=dict(script=script, seed=None, command=command+" --out results"))
    if args.support:
        record_source(rule, source, args.support)
    args.out.mkdir(exist_ok=True, parents=True)
    write_rule(args.out / (ident+".json"), rule)
    print(ident)


if __name__ == "__main__":
    main()
