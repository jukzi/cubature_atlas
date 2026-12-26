"""Search rules whose nodes all carry exactly the same weight (family equal_weights).

Domains: interval (symmetric nodes, Legendre basis) and triangle (C3 or D3 orbits, Dubiner basis).
Only the node positions are unknowns; every weight is volume / N.

Usage:
    python code/equal_weights_search.py interval --degree 9 --points 9 --out rules/equal_weights/interval
    python code/equal_weights_search.py triangle --degree 12 --symmetry C3 --lattice 9 --out /tmp/eqw

The triangle start is the lattice of the centroids of the m^2 sub-triangles (D3 symmetric), solved with
Levenberg-Marquardt in the node coordinates; then whole orbits are removed one at a time (the orbit with the
closest neighbour first) and the system is solved again from the previous solution, until it no longer converges.
Every solution is written with seed and command.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
from numpy.polynomial import legendre as leg

TOL = 1e-14
TAG = "EQW"


# ------------------------------------------------------------------ interval

def interval_residual(y, degree, centre):
    m = degree // 2
    if m == 0:
        return np.zeros(0)
    vander = leg.legvander(y, 2 * m)[:, 2::2]
    centre_part = leg.legvander(np.array([0.0]), 2 * m)[0, 2::2] if centre else 0.0
    return (2 * vander.sum(axis=0) + centre_part) / (2 * len(y) + (1 if centre else 0))


def interval_jacobian(y, degree, centre):
    m = degree // 2
    k = len(y)
    jac = np.zeros((m, k))
    for j in range(1, m + 1):
        c = np.zeros(2 * j + 1)
        c[2 * j] = 1.0
        jac[j - 1] = 2 * leg.legval(y, leg.legder(c)) / (2 * k + (1 if centre else 0))
    return jac


def interval_search(degree, points, tries, seed):
    """Symmetric nodes +-y_j (and 0 for odd N); the odd moments vanish by symmetry.

    Start: the equidistant lattice (j + 1/2) / k with Gaussian noise of 0.02 from the seeded generator."""
    from scipy.optimize import least_squares
    rng = np.random.default_rng(seed)
    centre = points % 2
    k = points // 2
    if degree // 2 > k:
        return None
    if degree // 2 == 0:
        return [0.0] if centre else None
    for _ in range(tries):
        start = np.sort(np.clip((np.arange(k) + 0.5) / k + rng.normal(0, 0.02, k), 0, 1))
        res = least_squares(interval_residual, start, jac=interval_jacobian, args=(degree, centre), bounds=(0, 1),
                            xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200)
        if np.abs(res.fun).max() < 1e-14:
            y = np.sort(res.x)
            return [-v for v in y[::-1]] + ([0.0] if centre else []) + list(y)
    return None


# ------------------------------------------------------------------ triangle basis

def dubiner(x, y, degree):
    """Orthogonal (Dubiner) basis without the constant, values and the two partial derivatives at points (x, y)."""
    a = 2 * x + y - 1
    s = 1 - y
    t = 2 * y - 1
    n = len(x)
    q = [np.ones(n), a]
    qa = [np.zeros(n), np.ones(n)]
    qs = [np.zeros(n), np.zeros(n)]
    for i in range(1, degree):
        q.append(((2 * i + 1) * a * q[i] - i * s * s * q[i - 1]) / (i + 1))
        qa.append(((2 * i + 1) * (q[i] + a * qa[i]) - i * s * s * qa[i - 1]) / (i + 1))
        qs.append(((2 * i + 1) * a * qs[i] - i * (2 * s * q[i - 1] + s * s * qs[i - 1])) / (i + 1))
    vals = []
    dx = []
    dy = []
    for i in range(degree + 1):
        alpha = 2 * i + 1
        p = [np.ones(n)]
        dp = [np.zeros(n)]
        if degree - i >= 1:
            p.append(0.5 * ((alpha + 2) * t + alpha))
            dp.append(np.full(n, 0.5 * (alpha + 2)))
        for j in range(1, degree - i):
            c0 = 2 * (j + 1) * (j + alpha + 1) * (2 * j + alpha)
            c1 = (2 * j + alpha + 1) * (2 * j + alpha + 2) * (2 * j + alpha)
            c2 = (2 * j + alpha + 1) * alpha * alpha
            c3 = 2 * (j + alpha) * j * (2 * j + alpha + 2)
            p.append((c1 * t * p[j] + c2 * p[j] - c3 * p[j - 1]) / c0)
            dp.append((c1 * (p[j] + t * dp[j]) + c2 * dp[j] - c3 * dp[j - 1]) / c0)
        for j in range(degree - i + 1):
            if i == 0 and j == 0:
                continue
            scale = math.sqrt((2 * i + 1) * (2 * i + 2 * j + 2))
            vals.append(scale * q[i] * p[j])
            dx.append(scale * 2 * qa[i] * p[j])
            dy.append(scale * ((qa[i] - qs[i]) * p[j] + q[i] * 2 * dp[j]))
    return np.array(vals), np.array(dx), np.array(dy)


# ------------------------------------------------------------------ triangle orbits

CYCLIC = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
MIRROR = [(1, 0, 2), (0, 2, 1), (2, 1, 0)]


def orbit_points(rep, sym):
    """All points of one orbit from the barycentric representative rep = (l1, l2, l3)."""
    perms = CYCLIC + (MIRROR if sym == "D3" else [])
    return [tuple(rep[i] for i in p) for p in perms]


def centroid_lattice(m):
    """Centroids of the m^2 sub-triangles of the m-fold subdivision, as barycentric triples."""
    out = []
    for i in range(m):
        for j in range(m - i):
            k = m - 1 - i - j
            out.append(((i + 1 / 3) / m, (j + 1 / 3) / m, (k + 1 / 3) / m))
    for i in range(m - 1):
        for j in range(m - 1 - i):
            k = m - 2 - i - j
            out.append(((i + 2 / 3) / m, (j + 2 / 3) / m, (k + 2 / 3) / m))
    return out


def make_orbits(points, sym):
    """Group lattice points into orbits; returns a list of (representative, size)."""
    left = {tuple(round(v, 9) for v in p) for p in points}
    orbits = []
    for p in sorted(points):
        key = tuple(round(v, 9) for v in p)
        if key not in left:
            continue
        orb = {tuple(round(v, 9) for v in q) for q in orbit_points(p, sym)}
        for q in orb:
            left.discard(q)
        orbits.append((p, len(orb)))
    return orbits


class Rule:
    """Equal-weight rule from orbit representatives in Duffy coordinates (u, v): l1 = u (1 - v), l2 = v."""

    def __init__(self, reps, sizes, sym, degree):
        self.sym = sym
        self.sizes = list(sizes)
        self.degree = degree
        self.N = int(sum(sizes))
        perm = CYCLIC + (MIRROR if sym == "D3" else [])
        self.perm = perm

    def expand(self, reps):
        xs = []
        ys = []
        owner = []
        for o, (l1, l2, l3) in enumerate(reps):
            seen = set()
            for p in self.perm:
                lam = (l1, l2, l3)
                pt = tuple(lam[i] for i in p)
                key = tuple(round(v, 9) for v in pt)
                if key in seen:
                    continue
                seen.add(key)
                xs.append(pt[0])
                ys.append(pt[1])
                owner.append((o, p))
        return np.array(xs), np.array(ys), owner


def lams_empty():
    return []


def solve_orbits(reps, degree, sym, steps=100):
    """Levenberg-Marquardt on the orbit representatives (l1, l2); l3 = 1 - l1 - l2. Returns reps and residual."""
    from scipy.optimize import least_squares
    reps = [tuple(r) for r in reps]
    perm = CYCLIC + (MIRROR if sym == "D3" else [])
    # which permutations give distinct points for each orbit is fixed by the start (mirror and centre orbits)
    plist = []
    for r in reps:
        seen = {}
        for p in perm:
            pt = tuple(r[i] for i in p)
            key = tuple(round(v, 7) for v in pt)
            if key not in seen:
                seen[key] = p
        plist.append(list(seen.values()))
    # free coordinates: a mirror orbit has l1 = l2 type constraint kept by parametrising with one value
    kinds = []
    for r, ps in zip(reps, plist):
        n = len(ps)
        if n == 1:
            kinds.append("centre")
        elif sym == "D3" and n == 3:
            kinds.append("mirror")
        else:
            kinds.append("generic")
    mirror_axes = []
    for r, kd in zip(reps, kinds):
        if kd == "mirror":
            # find which two barycentric coordinates are equal
            pairs = [(0, 1), (0, 2), (1, 2)]
            best = min(pairs, key=lambda q: abs(r[q[0]] - r[q[1]]))
            odd = ({0, 1, 2} - set(best)).pop()
            mirror_axes.append(odd)
        else:
            mirror_axes.append(None)

    def lam_of(params):
        out = []
        k = 0
        for kd, ax in zip(kinds, mirror_axes):
            if kd == "centre":
                out.append((1 / 3, 1 / 3, 1 / 3))
            elif kd == "mirror":
                s = params[k]
                k += 1
                v = [0.0, 0.0, 0.0]
                v[ax] = 1 - 2 * s
                for i in range(3):
                    if i != ax:
                        v[i] = s
                out.append(tuple(v))
            else:
                l1, l2 = params[k], params[k + 1]
                k += 2
                out.append((l1, l2, 1 - l1 - l2))
        return out

    start = []
    for r, kd, ax in zip(reps, kinds, mirror_axes):
        if kd == "mirror":
            start.append(sum(r[i] for i in range(3) if i != ax) / 2)
        elif kd == "generic":
            start.extend([r[0], r[1]])
    start = np.array(start)

    def build(params):
        lams = lam_of(params)
        X = []
        Y = []
        cols = []
        dX = []
        dY = []
        k = 0
        index = 0
        # derivative of the point coordinates (l1, l2) of each image with respect to the parameters
        for o, (kd, ax) in enumerate(zip(kinds, mirror_axes)):
            lam = lams[o]
            for p in plist[o]:
                X.append(lam[p[0]])
                Y.append(lam[p[1]])
            if kd == "centre":
                dl = []
            elif kd == "mirror":
                v = [-0.0] * 3
                d = [0.0, 0.0, 0.0]
                d[ax] = -2.0
                for i in range(3):
                    if i != ax:
                        d[i] = 1.0
                dl = [d]
            else:
                dl = [[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]]
            for p in plist[o]:
                dX.append([d[p[0]] for d in dl])
                dY.append([d[p[1]] for d in dl])
            index += len(plist[o])
        return np.array(X), np.array(Y), dX, dY

    nparam = len(start)
    owner_param = []
    k = 0
    for kd in kinds:
        if kd == "centre":
            owner_param.append([])
        elif kd == "mirror":
            owner_param.append([k])
            k += 1
        else:
            owner_param.append([k, k + 1])
            k += 2
    point_owner = []
    for o in range(len(reps)):
        point_owner += [o] * len(plist[o])

    def fun(params):
        X, Y, _, _ = build(params)
        v, _, _ = dubiner(X, Y, degree)
        return v.mean(axis=1)

    def jac(params):
        X, Y, dX, dY = build(params)
        v, vx, vy = dubiner(X, Y, degree)
        n = len(X)
        JT = np.zeros((nparam, v.shape[0]))
        for a in range(2):
            col = np.array([owner_param[point_owner[pi]][a] if len(owner_param[point_owner[pi]]) > a else -1 for pi in range(n)])
            dxa = np.array([dX[pi][a] if len(dX[pi]) > a else 0.0 for pi in range(n)])
            dya = np.array([dY[pi][a] if len(dY[pi]) > a else 0.0 for pi in range(n)])
            mask = col >= 0
            contrib = (vx[:, mask] * dxa[mask] + vy[:, mask] * dya[mask]) / n
            np.add.at(JT, col[mask], contrib.T)
        return JT.T

    if nparam == 0:
        if not reps:
            return lams_empty(), 9.0, -1.0, start
        r0 = fun(start)
        X0, Y0, _, _ = build(start)
        return lam_of(start), float(np.abs(r0).max()), float(min(X0.min(), Y0.min(), (1 - X0 - Y0).min())), start
    lo = np.full(nparam, 0.0)
    hi = np.full(nparam, 1.0)
    res = least_squares(fun, start, jac=jac, bounds=(lo, hi), method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        max_nfev=steps)
    lams = lam_of(res.x)
    X, Y, _, _ = build(res.x)
    inside = min(X.min(), Y.min(), (1 - X - Y).min())
    # the images of one orbit must stay distinct: a node pair that merged would carry a double weight
    owner = np.array(point_owner)
    P = np.stack([X, Y], axis=1)
    for o in range(len(reps)):
        Q = P[owner == o]
        if len(Q) > 1:
            gap = np.linalg.norm(Q[:, None, :] - Q[None, :, :], axis=2) + np.eye(len(Q)) * 9
            if gap.min() < 1e-6:
                return lams, 9.0, inside, res.x
    return lams, float(np.abs(res.fun).max()), float(inside), res.x


def triangle_search(degree, sym, m, log=print):
    """Start from the centroid lattice, solve, then drop orbits while the system stays solvable.

    Returns the list of (N, orbit representatives) of every converged stage, smallest last."""
    orbits = make_orbits(centroid_lattice(m), sym)
    reps = [o[0] for o in orbits]
    found = []
    lams, resid, inside, _ = solve_orbits(reps, degree, sym)
    log("start N=%d residual %.1e inside %.3g" % (sum(len(set(tuple(round(v, 7) for v in q) for q in orbit_points(r, sym))) for r in lams), resid, inside))
    if resid > TOL or inside <= 1e-6:
        return found
    while True:
        n_now = sum(len(set(tuple(round(v, 7) for v in q) for q in orbit_points(r, sym))) for r in lams)
        found.append((n_now, [list(map(float, r)) for r in lams]))
        # candidates: orbits ordered by smallest distance of any of its points to another point of the rule
        pts = []
        for o, r in enumerate(lams):
            for q in set(tuple(round(v, 12) for v in p) for p in orbit_points(r, sym)):
                pts.append((o, q[0], q[1]))
        arr = np.array([[p[1], p[2]] for p in pts])
        own = np.array([p[0] for p in pts])
        dist = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=2)
        dist[own[:, None] == own[None, :]] = 9.0
        near = np.array([dist[own == o].min() for o in range(len(lams))])
        order = list(np.argsort(near))
        ok = False
        batch = max(1, len(lams) // 12)
        while True:
            # remove the `batch` orbits with the closest neighbours at once; if that fails, try fewer
            drop = set(int(o) for o in order[:batch])
            trial = [r for i, r in enumerate(lams) if i not in drop]
            if trial:
                l2, resid, inside, _ = solve_orbits(trial, degree, sym)
                if resid <= TOL and inside > 1e-6:
                    lams = l2
                    ok = True
                    break
            if batch == 1:
                break
            batch = max(1, batch // 2)
        if ok:
            pass
        else:
            for o in order[1:]:
                trial = [r for i, r in enumerate(lams) if i != o]
                if not trial:
                    continue
                l2, resid, inside, _ = solve_orbits(trial, degree, sym)
                if resid <= TOL and inside > 1e-6:
                    lams = l2
                    ok = True
                    break
        if not ok:
            return found
        log("N=%d ok" % sum(len(set(tuple(round(v, 7) for v in q) for q in orbit_points(r, sym))) for r in lams))


# ------------------------------------------------------------------ rule files

SYM_CODE = {"interval": "C1", "triangle": "T2"}
VOLUME = {"interval": 2.0, "triangle": 0.5}


def rule_dict(domain, degree, nodes, command, seed, method):
    """Rule record of the atlas: all weights are the same float, the volume divided by the number of nodes."""
    count = len(nodes)
    weight = VOLUME[domain] / count
    margin = min(1 - abs(v) for p in nodes for v in p) if domain == "interval" else min(min(p[0], p[1], 1 - p[0] - p[1]) for p in nodes)
    quality = "PI" if margin >= 0 else "PO"
    return {
        "id": "CA-%s-%02d-%d-%s-%s" % (SYM_CODE[domain], degree, count, quality, TAG),
        "family": "equal_weights",
        "domain": domain,
        "dimension": 1 if domain == "interval" else 2,
        "degree": degree,
        "points": count,
        "quality": quality,
        "symmetry": "none",
        "origin": "found",
        "author": "Claude (AI-assisted)",
        "status": "numerical",
        "method": method,
        "reproduce": {"script": "code/equal_weights_search.py", "seed": seed, "command": command},
        "nodes": [list(map(float, p)) for p in nodes],
        "weights": [weight] * count,
    }


def write_rule_file(rule, out_dir):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    from rule_io import write_rule
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, rule["id"] + ".json")
    write_rule(path, rule)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="domain", required=True)
    a = sub.add_parser("interval")
    a.add_argument("--degree", type=int, required=True)
    a.add_argument("--points", type=int, required=True)
    a.add_argument("--tries", type=int, default=300)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", required=True)
    b = sub.add_parser("triangle")
    b.add_argument("--degree", type=int, required=True)
    b.add_argument("--symmetry", choices=["C3", "D3"], default="D3")
    b.add_argument("--lattice", type=int, required=True, help="m of the m^2 centroid lattice start")
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    command = "python " + " ".join(sys.argv)
    if args.domain == "interval":
        xs = interval_search(args.degree, args.points, args.tries, args.seed)
        if xs is None:
            print("no solution")
            return 1
        rule = rule_dict("interval", args.degree, [[x] for x in xs], command, args.seed,
                         "Equal weights 2/N. Symmetric nodes, Levenberg-Marquardt on the even Legendre moments from the noisy lattice start (seeded)")
        print(write_rule_file(rule, args.out))
        return 0
    if args.degree == 1:
        found = [(1, [[1 / 3, 1 / 3, 1 / 3]])]
    else:
        found = triangle_search(args.degree, args.symmetry, args.lattice)
    if not found:
        print("no solution")
        return 1
    count, lams = found[-1]
    pts = []
    for r in lams:
        for q in sorted(set(tuple(round(v, 12) for v in p) for p in orbit_points(r, args.symmetry))):
            pts.append(q)
    # take the unrounded coordinates of the orbit images
    pts = []
    seen = set()
    for r in lams:
        for q in orbit_points(r, args.symmetry):
            key = tuple(round(v, 9) for v in q)
            if key in seen:
                continue
            seen.add(key)
            pts.append([q[0], q[1]])
    rule = rule_dict("triangle", args.degree, pts, command, None,
                     "Equal weights 1/(2N). Start: centroid lattice of the m^2 sub-triangles (D3 symmetric), Levenberg-Marquardt on the orbit coordinates with analytic Jacobian in the Dubiner basis, then whole orbits are removed while the system stays solvable")
    print(write_rule_file(rule, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
