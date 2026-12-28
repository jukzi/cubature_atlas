"""Remove D3h orbits from a fully symmetric triangle times Legendre product."""
import argparse
import itertools
from math import factorial
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from atlas_kernels import compiled
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from build_atlas import moment_residual
from rule_io import load_rule, write_rule


def product(rule, n):
    """One row per orbit: ordered barycentric triple, nonnegative height and total mass."""
    heights, weights = np.polynomial.legendre.leggauss(n//2+1)
    groups = {}
    for (x, y), w in zip(rule["nodes"], rule["weights"]):
        a, b, c = sorted([x, y, 1-x-y])
        if c-a < 1e-9:
            a = b = c = 1/3
        elif b-a < 1e-9:
            b = a
            c = 1-2*a
        elif c-b < 1e-9:
            b = c = (1-a)/2
        for z, weight in zip(heights, weights):
            key = tuple(np.round([a, b, c, abs(z)], 10))
            row = groups.setdefault(key, [a, b, c, abs(z), 0.])
            row[4] += w*weight
    return np.array(list(groups.values()))


def orbit_rows(rule):
    """Recover a D3h orbit layout from a compatible prism rule, preserving stabilizers."""
    groups = {}
    for (x, y, z), w in zip(rule["nodes"], rule["weights"]):
        a, b, c = sorted([x, y, 1-x-y])
        key = tuple(np.round([a,b,c,abs(z)], 10))
        groups.setdefault(key, []).append((a,b,c,abs(z),w))
    rows = []
    for group in groups.values():
        data = np.asarray(group)
        a,b,c,z = data[:,:4].mean(axis=0)
        if c-a < 1e-9:
            a = b = c = 1/3
        elif b-a < 1e-9:
            a = b = (a+b)/2
            c = 1-2*a
        elif c-b < 1e-9:
            b = c = (1-a)/2
        if z < 1e-9:
            z = 0.
        rows.append((a,b,c,z,data[:,4].sum()))
    rows = np.asarray(rows)
    if len(expand(rows)[1]) != len(rule["weights"]):
        raise ValueError("Warm prism orbit reconstruction changed its node count")
    return rows


def exact_invariant_moments(powers):
    """Analytic integrals of (3 e2)^i (27 e3)^j z^(2k) on the prism.

    Expand the multinomial (ab+bc+ca)^i; each barycentric monomial's
    integral is p!q!r!/(p+q+r+2)!, and the z integral is 2/(2k+1).
    Integer numerator accumulation avoids cancellation or dependence on a
    rounded or insufficiently accurate starting rule.
    """
    values = []
    for i,j,k in powers:
        i,j,k = int(i),int(j),int(k)
        total = 0
        for u in range(i+1):
            for v in range(i-u+1):
                w = i-u-v
                m = factorial(i)//(factorial(u)*factorial(v)*factorial(w))
                total += m*factorial(u+w+j)*factorial(u+v+j)*factorial(v+w+j)
        values.append(2*3**i*27**j*total/(factorial(2*i+3*j+2)*(2*k+1)))
    return np.asarray(values)


def expand(rows):
    points = []
    weights = []
    for a, b, c, z, w in rows:
        orbit = sorted({(x, y, h) for x, y, _ in itertools.permutations((a,b,c)) for h in (z,-z)})
        points.extend(orbit)
        weights.extend([w/len(orbit)]*len(orbit))
    return np.array(points), np.array(weights)


def candidates(rows):
    """Try deletions, then collapse onto the midplane, an axis or a median."""
    for i in np.argsort(rows[:,4]):
        yield np.delete(rows, i, 0)
    for i in np.argsort(rows[:,4]):
        a, b, c, z, w = rows[i]
        if z:
            trial = rows.copy()
            trial[i,3] = 0
            yield trial
        if a != c:
            trial = rows.copy()
            trial[i,:3] = 1/3
            yield trial
        if a != b and b != c:
            for k in (0, 1):
                trial = rows.copy()
                trial[i,k:k+2] = trial[i,k:k+2].mean()
                yield trial
    # The most compact published rules often have exactly as many free
    # parameters as equations. Removing one orbit then necessarily loses
    # degrees of freedom. Replace a larger orbit by smaller ones instead:
    # 12 -> 6+2 (4 -> 5 parameters), or 6 -> 3+2 (3 -> 4).
    # These are starts, not exact identities; every fit must pass the same
    # independent monomial, positivity, uniqueness and symmetry checks.
    for i in np.argsort(rows[:,4]):
        a,b,c,z,w = rows[i]
        if a == c or (not z and (a == b or b == c)):
            continue
        for k in (0,1):
            bary = np.array([a,b,c])
            bary[k:k+2] = bary[k:k+2].mean()
            height = 0.9*z if z else 0.17
            median_height = z if z and a != b and b != c else 0.
            replacement = np.array([[*bary, median_height, 0.7*w],
                                    [1/3,1/3,1/3,height,0.3*w]])
            trial = np.vstack([np.delete(rows,i,axis=0), replacement])
            if len(expand(trial)[1]) < len(expand(rows)[1]):
                yield trial


def _prism_invariants(rows, powers, values, matrix, jac):
    for p in range(len(rows)):
        a, b, c, z, w = rows[p]
        base0 = 3*(a*b+b*c+c*a)
        base1 = 27*a*b*c
        base2 = z*z
        for r in range(len(powers)):
            i, j, k = powers[r]
            term0, term1, term2 = base0**i, base1**j, base2**k
            value = (term0*term1)*term2
            values[r, p] = value
            if not jac:
                continue
            d0 = i * base0**max(i-1, 0)
            d0 *= term1*term2*w
            d1 = j * base1**max(j-1, 0)
            d1 *= term2*term0*w
            d2 = k * base2**max(k-1, 0)
            d2 *= term0*term1*w
            matrix[r, p, 0] = d0*(3*(b+c)) + d1*(27*b*c)
            matrix[r, p, 1] = d0*(3*(a+c)) + d1*(27*a*c)
            matrix[r, p, 2] = d0*(3*(a+b)) + d1*(27*a*b)
            matrix[r, p, 3] = d2*(2*z)
            matrix[r, p, 4] = value


_prism_invariants_fast = compiled(_prism_invariants)


def invariant_moments(rows, powers):
    if _prism_invariants_fast is not None:
        values = np.empty((len(powers), len(rows)))
        _prism_invariants_fast(rows, powers, values, np.empty((0, 0, 0)), False)
        return values @ rows[:, 4]
    a, b, c, z, w = rows.T
    base = np.array([3*(a*b+b*c+c*a), 27*a*b*c, z*z])
    return np.prod(base[None,:,:]**powers[:,:,None], axis=1) @ w


def invariant_jacobian(rows, powers):
    if _prism_invariants_fast is not None:
        values = np.empty((len(powers), len(rows)))
        matrix = np.empty((len(powers), len(rows), 5))
        _prism_invariants_fast(rows, powers, values, matrix, True)
        return matrix
    a, b, c, z, w = rows.T
    zero = np.zeros_like(z)
    base = np.array([3*(a*b+b*c+c*a), 27*a*b*c, z*z])
    grad = np.array([[3*(b+c), 3*(a+c), 3*(a+b), zero],
                     [27*b*c, 27*a*c, 27*a*b, zero],
                     [zero, zero, zero, 2*z]])
    terms = base[None,:,:]**powers[:,:,None]
    matrix = np.zeros((len(powers), len(w), 5))
    matrix[:,:,4] = terms.prod(1)
    for k in range(3):
        e = powers[:,k,None]
        derivative = e*base[k]**np.maximum(e-1, 0)
        derivative *= terms[:,(k+1)%3]*terms[:,(k+2)%3]*w
        matrix[:,:,:4] += derivative[:,:,None]*grad[k].T
    return matrix


class ReductionDeadline(Exception):
    pass


def reduce_product(rows, n, *, deadline=None, max_attempts=None, checkpoint=None):
    """Remove or demote D3h orbits, with a soft deadline and durable valid checkpoints."""
    powers = np.array([(i,j,k) for i in range(n//2+1) for j in range(n//3+1)
                       for k in range(n//2+1) if 2*i+3*j+2*k <= n])
    target = exact_invariant_moments(powers)
    attempts = 0

    def check_deadline():
        if deadline is not None and time.monotonic() >= deadline:
            raise ReductionDeadline

    try:
        while len(rows) > 1:
            old_count = len(expand(rows)[1])
            for rest in candidates(rows):
                check_deadline()
                if max_attempts is not None and attempts >= max_attempts:
                    print(f"Prism fit budget exhausted after {attempts} attempted fits.", flush=True)
                    return rows
                # Each linear orbit direction touches just one row. Restrict
                # the Jacobian directly instead of multiplying by an enormous
                # dense mostly-zero basis at every residual evaluation.
                indices, directions = [], []
                for i, (a,b,c,z,w) in enumerate(rest):
                    moves = [(0,0,0,0,1)]
                    if z:
                        moves.append((0,0,0,1,0))
                    if a != b:
                        moves.append((-2,1,1,0,0))
                    if b != c:
                        moves.append((1,1,-2,0,0))
                    indices.extend([i]*len(moves))
                    directions.extend(moves)
                if len(directions) < len(target):
                    continue
                indices = np.asarray(indices)
                basis = np.asarray(directions, dtype=float)

                def unpack(v):
                    result = rest.copy()
                    np.add.at(result, indices, v[:,None]*basis)
                    return result

                def residual(v):
                    check_deadline()
                    return (invariant_moments(unpack(v), powers)-target)/target

                def jacobian(v):
                    check_deadline()
                    matrix = invariant_jacobian(unpack(v), powers)
                    return np.einsum("rpk,pk->rp", matrix[:,indices,:], basis)/target[:,None]

                attempts += 1
                fit = least_squares(residual, np.zeros(len(basis)), jac=jacobian, max_nfev=150,
                                    gtol=1e-15, ftol=1e-15, xtol=1e-15)
                trial = unpack(fit.x)
                trial[:,3] = abs(trial[:,3])
                if trial[:,:3].min() < 0 or trial[:,3].max() > 1 or trial[:,4].min() <= 1e-9:
                    continue
                x, w = expand(trial)
                if len(w) >= old_count or (len(w) > 1 and pdist(x).min() < 1e-6):
                    continue
                if moment_residual("prism", n, x, w) < 3e-14:
                    rows = trial
                    if checkpoint is not None:
                        checkpoint(rows)
                    break
            else:
                break
    except ReductionDeadline:
        print(f"Prism soft deadline reached after {attempts} attempted fits; keeping last valid reduction.", flush=True)
    print(f"Prism attempted {attempts} admissible orbit fits.", flush=True)
    return rows


def low_degree_subset(rows, n):
    """Keep the axial pair and one or two median triples in the midplane.

    A median triple has barycentrics (1-t,1-t,1+2t)/3 up to permutation.
    Matching its radial moments of orders 2 and 3 amounts to 1/4 and 1/10.
    The remaining mass on the axis supplies the vertical second moment.
    """
    if n not in (2, 3) or len(rows) < 6:
        return rows
    radii = np.array([0.75]) if n == 2 else np.array([-0.48, 0.82])
    powers = np.arange(2, n+1)[:,None]
    masses = np.linalg.solve(radii**powers, [0.25, 0.1][:n-1])
    axial = 1-masses.sum()
    result = [[1/3, 1/3, 1/3, np.sqrt(1/(3*axial)), axial]]
    for t, mass in zip(radii, masses):
        result.append([*sorted([(1-t)/3, (1-t)/3, (1+2*t)/3]), 0, mass])
    return np.array(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("triangle", type=Path, nargs="?")
    parser.add_argument("--from-rule", type=Path, help="resume from a compatible full-symmetric prism rule")
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--time-limit", type=float, default=None, help="soft wall budget in seconds")
    parser.add_argument("--max-attempts", type=int, default=None)
    args = parser.parse_args(argv)
    if (args.triangle is None) == (args.from_rule is None):
        parser.error("Choose exactly one triangle or --from-rule prism start")
    if args.time_limit is not None and args.time_limit <= 0:
        parser.error("--time-limit must be positive")
    if args.max_attempts is not None and args.max_attempts <= 0:
        parser.error("--max-attempts must be positive")
    deadline = time.monotonic() + args.time_limit if args.time_limit is not None else None
    n = args.degree
    r = load_rule(args.from_rule or args.triangle)
    expected_domain = "prism" if args.from_rule else "triangle"
    from atlas_symmetry import rule_symmetry_key
    if r["domain"] != expected_domain or r["quality"] != "PI" or rule_symmetry_key(r) != "full" or r["degree"] < n:
        parser.error(f"Expected a positive fully symmetric {expected_domain} rule of sufficient degree")
    if args.from_rule:
        start = orbit_rows(r)
        method = f"D3h orbit deletion from compact prism {r['id']}, refitting analytic invariant moments. "
    else:
        # A midplane in the initial product also permits 3-point orbits.
        start = product(r, 4 if n in (2, 3) else n)
        method = f"D3h orbit deletion from {r['id']} times Gauss-Legendre, refitting analytic invariant moments. "
    initial_count = len(expand(start)[1])
    args.out.mkdir(exist_ok=True, parents=True)
    best_count = initial_count
    command = "OPENBLAS_NUM_THREADS=1 python " + shlex.join(sys.argv if argv is None else ["code/prism_full_reduce.py", *argv])
    replay = dict(r.get("reproduce", dict(seed=None, command="")))
    replay["script"] = "code/prism_full_reduce.py"
    replay["command"] = " && ".join(filter(None, [replay["command"], command]))

    def checkpoint(rows):
        nonlocal best_count
        x, w = expand(rows)
        if len(w) >= best_count or moment_residual("prism", n, x, w) > 1e-13:
            return
        rid = f"CA-W3-{n:02d}-{len(w)}-PI-MSYM"
        rule = dict(id=rid, domain="prism", dimension=3, degree=n, points=len(w), quality="PI",
                    family="minimal_fully_symmetric", status="proposed", origin="found",
                    author="OpenAI Codex (AI-assisted)", method=method+r.get("source", r.get("method", "")),
                    reproduce=replay, nodes=x.tolist(), weights=w.tolist())
        # Atomically expose only a completely serialized, numerically checked
        # checkpoint to the parent process, even on hard cancellation.
        target = args.out/(rid+".json")
        temporary = target.with_suffix(".tmp")
        write_rule(temporary, rule)
        temporary.replace(target)
        best_count = len(w)
        print(initial_count, rid, flush=True)

    initial = start if args.from_rule else low_degree_subset(start, n)
    checkpoint(initial)
    reduce_product(initial, n, deadline=deadline, max_attempts=args.max_attempts, checkpoint=checkpoint)
    if best_count == initial_count:
        print("No valid smaller prism rule found; unchanged warm/product start not emitted.", flush=True)


if __name__ == "__main__":
    main()
