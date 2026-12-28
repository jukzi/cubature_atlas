"""Remove D3h orbits from a fully symmetric triangle times Legendre product."""
import argparse
import itertools
from pathlib import Path
import shlex
import sys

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


def reduce_product(rows, n):
    """Match the elementary symmetric invariants e2, e3 and z² of the exact product."""
    powers = np.array([(i,j,k) for i in range(n//2+1) for j in range(n//3+1)
                       for k in range(n//2+1) if 2*i+3*j+2*k <= n])
    def moments(r):
        return invariant_moments(r, powers)

    target = moments(rows)
    while len(rows) > 1:
        for rest in candidates(rows):
            # Linear variations preserve the stabilizer and barycentric sum.
            directions = []
            for i, (a,b,c,z,w) in enumerate(rest):
                moves = [(0,0,0,0,1)]
                if z:
                    moves.append((0,0,0,1,0))
                if a != b:
                    moves.append((-2,1,1,0,0))
                if b != c:
                    moves.append((1,1,-2,0,0))
                for move in moves:
                    delta = np.zeros_like(rest)
                    delta[i] = move
                    directions.append(delta.ravel())
            if len(directions) < len(target):
                continue
            basis = np.array(directions)

            def unpack(v):
                return rest + (v @ basis).reshape(rest.shape)

            def residual(v):
                return (moments(unpack(v))-target)/target

            def jacobian(v):
                """Chain rule for the three invariants, then restrict to orbit directions."""
                matrix = invariant_jacobian(unpack(v), powers)
                return (matrix.reshape(len(powers), -1) @ basis.T)/target[:,None]

            fit = least_squares(residual, np.zeros(len(basis)), jac=jacobian, max_nfev=150,
                                gtol=1e-15, ftol=1e-15, xtol=1e-15)
            trial = unpack(fit.x)
            trial[:,3] = abs(trial[:,3])
            if trial[:,:3].min() < 0 or trial[:,3].max() > 1 or trial[:,4].min() <= 1e-9:
                continue
            x, w = expand(trial)
            if len(w) > 1 and pdist(x).min() < 1e-6:
                continue
            if len(w) < len(expand(rows)[1]) and moment_residual("prism", n, x, w) < 3e-14:
                rows = trial
                break
        else:
            break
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("triangle", type=Path)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    n = args.degree
    r = load_rule(args.triangle)
    if r["domain"] != "triangle" or r["symmetry"] != "full" or r["degree"] < n:
        parser.error("Expected a fully symmetric triangle rule of sufficient degree")
    # A midplane in the initial product also permits 3-point orbits.
    start = product(r, 4 if n in (2, 3) else n)
    x, w = expand(reduce_product(low_degree_subset(start, n), n))
    if moment_residual("prism", n, x, w) > 1e-13:
        raise ValueError("Inaccurate product")
    rid = f"CA-W3-{n:02d}-{len(w)}-PI-MSYM"
    command = "OPENBLAS_NUM_THREADS=1 python " + shlex.join(sys.argv)
    replay = r.get("reproduce", dict(seed=None, command=""))
    replay["script"] = "code/prism_full_reduce.py"
    replay["command"] = " && ".join(filter(None, [replay["command"], command]))
    method = f"D3h orbit deletion from {r['id']} times Gauss-Legendre, refitting invariant moments. "
    rule = dict(id=rid, domain="prism", dimension=3, degree=n, points=len(w), quality="PI",
                family="minimal_fully_symmetric", status="proposed", origin="found",
                author="OpenAI Codex (AI-assisted)", method=method+r.get("source", r["method"]),
                reproduce=replay, nodes=x.tolist(), weights=w.tolist())
    args.out.mkdir(exist_ok=True, parents=True)
    write_rule(args.out/(rid+".json"), rule)
    print(len(expand(start)[1]), rid, flush=True)


if __name__ == "__main__":
    main()
