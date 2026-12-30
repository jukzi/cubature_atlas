"""Boundary-collocated rules of the family boundary_collocated on the unit ball, fully octahedral (O_h).

The nodes on the sphere r = 1 are a positive Lebedev rule of degree >= n at fixed positions, so the boundary criterion holds by
construction; their volume weights are free.  Interior orbits (radius r = sin(s), direction from angles) and all orbit weights
are fitted by Levenberg-Marquardt (no step reduces a weight below 0.3 times its value, so weights stay positive) to the invariant moments: symmetrised products P_2i(x) P_2j(y) P_2k(z),
i >= j >= k, i + j + k <= n // 2.  Orbit structures with unknowns >= equations are tried from few to many nodes, or (--eliminate, higher degrees) a
rule with more orbits than needed is solved and orbits are deleted one at a time.

    python code/ball_sbp_collocated.py --degree 9 --out results
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import lebedev_rule

PERMS = np.array(list(itertools.permutations(range(3))))
SIGNS = np.array(list(itertools.product((1, -1), repeat=3)))
# interior orbit types: name, number of nodes, number of direction angles
TYPES = [("O", 1, 0), ("A1", 6, 0), ("A2", 12, 0), ("A3", 8, 0), ("B", 24, 1), ("C", 24, 1), ("D", 48, 2)]


def direction(kind, a):
    """Unit direction and its derivatives with respect to the angles."""
    if kind in ("O", "A1"):
        return np.array([1.0, 0, 0]), []
    if kind == "A2":
        return np.array([1.0, 1, 0]) / np.sqrt(2), []
    if kind == "A3":
        return np.array([1.0, 1, 1]) / np.sqrt(3), []
    c, s = np.cos(a[0]), np.sin(a[0])
    if kind == "B":
        return np.array([c, s, 0]), [np.array([-s, c, 0])]
    if kind == "C":
        h = np.sqrt(0.5)
        return np.array([c * h, c * h, s]), [np.array([-s * h, -s * h, c])]
    c2, s2 = np.cos(a[1]), np.sin(a[1])
    return np.array([c * c2, s * c2, s2]), [np.array([-s * c2, c * c2, 0]), np.array([-c * s2, -s * s2, c2])]


def legendre(x, deg):
    """P_0..P_deg and derivatives at the points x (rows: degree)."""
    p = np.zeros((deg + 1,) + x.shape)
    d = np.zeros_like(p)
    p[0] = 1
    if deg:
        p[1] = x
        d[1] = 1
    for k in range(1, deg):
        p[k + 1] = ((2 * k + 1) * x * p[k] - k * p[k - 1]) / (k + 1)
        d[k + 1] = d[k - 1] + (2 * k + 1) * p[k]
    return p, d


class System:
    def __init__(self, n):
        self.n = n
        h = n // 2
        self.idx = np.array([(i, j, k) for i in range(h + 1) for j in range(i + 1) for k in range(j + 1) if i + j + k <= h]) * 2
        # exact integrals by a product quadrature of the ball
        u, wu = np.polynomial.legendre.leggauss(n + 2)
        r, wr = (u + 1) / 2, wu / 2
        zq, wz = np.polynomial.legendre.leggauss(n + 2)
        phi = 2 * np.pi * np.arange(2 * n + 4) / (2 * n + 4)
        st = np.sqrt(1 - zq * zq)
        S = np.stack([np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi)), np.outer(zq, np.ones(len(phi)))], -1).reshape(-1, 3)
        WS = np.outer(wz, np.full(len(phi), 2 * np.pi / len(phi))).ravel()
        t = 0
        for ri, wi in zip(r, wr):
            t = t + wi * ri * ri * (self.values(ri * S)[0] @ WS)
        self.t = t

    def values(self, P):
        """Symmetrised basis at the points P (m x 3): values (M x m) and gradients (M x m x 3)."""
        tab = [legendre(P[:, c], self.n) for c in range(3)]
        V = 0
        G = [0, 0, 0]
        for perm in PERMS:
            f = [tab[c][0][self.idx[:, perm[c]]] for c in range(3)]
            df = [tab[c][1][self.idx[:, perm[c]]] for c in range(3)]
            V = V + f[0] * f[1] * f[2]
            G[0] = G[0] + df[0] * f[1] * f[2]
            G[1] = G[1] + f[0] * df[1] * f[2]
            G[2] = G[2] + f[0] * f[1] * df[2]
        return V / 6, np.stack(G, -1) / 6


def boundary_orbits(n):
    """Lebedev rule of degree >= n: list of (canonical point, orbit size)."""
    for d in range(3, 132, 2):
        if d >= n:
            try:
                x, w = lebedev_rule(d)
            except (ValueError, NotImplementedError):
                continue
            if w.min() > 0:      # the facet criterion needs positive weights (degree 13 has a negative one)
                break
    key = -np.sort(-np.abs(x.T), axis=1)
    _, first, count = np.unique(np.round(key, 10), axis=0, return_index=True, return_counts=True)
    pts = key[first]
    return pts / np.linalg.norm(pts, axis=1)[:, None], count


def residual(sys_, types, bvals, z):
    """Residual and Jacobian; z = boundary orbit weights, then per interior orbit (weight, [s, angles])."""
    nb = bvals.shape[1]
    M = len(sys_.t)
    J = np.zeros((M, len(z)))
    R = -sys_.t + bvals @ z[:nb]
    J[:, :nb] = bvals
    pts, meta, k = [], [], nb
    for kind in types:
        iv = k
        k += 1
        if kind == "O":
            pts.append(np.zeros(3))
            meta.append((iv, []))
            continue
        na = dict((t[0], t[2]) for t in TYPES)[kind]
        s = z[k]
        d, dd = direction(kind, z[k + 1:k + 1 + na])
        r = np.sin(s)
        pts.append(r * d)
        meta.append((iv, [(k, np.cos(s) * d)] + [(k + 1 + j, r * dd[j]) for j in range(na)]))
        k += 1 + na
    if pts:
        V, G = sys_.values(np.array(pts))
        for o, (iv, der) in enumerate(meta):
            w = z[iv]
            R += w * V[:, o]
            J[:, iv] = V[:, o]
            for col, dp in der:
                J[:, col] = w * (G[:, o, :] @ dp)
    return R, J


def solve(sys_, types, bvals, z, iters=300, patience=0.25):
    nb = bvals.shape[1]
    weights = np.r_[np.arange(nb), [sl.start for sl in blocks(types, nb)]].astype(int)
    R, J = residual(sys_, types, bvals, z)
    f = R @ R
    lam = 1e-3
    mark = f
    for it in range(iters):
        g = J.T @ R
        A = J.T @ J
        D = np.diag(A) + 1e-6
        while True:
            step = -np.linalg.solve(A + lam * np.diag(D), g)
            z2 = z + step
            z2[weights] = np.maximum(z2[weights], 0.3 * z[weights])
            R2, J2 = residual(sys_, types, bvals, z2)
            f2 = R2 @ R2
            if f2 < f:
                z, R, J, f = z2, R2, J2, f2
                lam = max(lam / 4, 1e-12)
                break
            lam *= 8
            if lam > 1e10:
                return z, np.abs(R).max()
        if np.abs(R).max() < 2e-15:
            break
        if it % 25 == 24:
            if f > patience * mark or (patience < 0.5 and it > 60 and f > 1e-8):
                break
            mark = f
    return z, np.abs(R).max()


def structures(M, nb, slack):
    """Interior orbit counts with unknowns in [M, M + slack], ordered by number of nodes."""
    cost = [1 + (0 if t[0] == "O" else 1 + t[2]) for t in TYPES]
    need = M - nb
    out = []

    def rec(i, counts, unk, nodes):
        if i == len(TYPES):
            if need <= unk <= need + slack:
                out.append((nodes, unk, tuple(counts)))
            return
        limit = 1 if TYPES[i][0] == "O" else (need + slack - unk) // cost[i]
        if TYPES[i][0].startswith("A"):
            limit = min(limit, 1 + need // 6)
        for c in range(max(limit, 0) + 1):
            if unk + c * cost[i] > need + slack:
                break
            rec(i + 1, counts + [c], unk + c * cost[i], nodes + c * TYPES[i][1])

    rec(0, [], 0, 0)
    out.sort()
    return out


def expand(types, z, bpts, bcount):
    """All nodes (x, y, z, w) of a solution."""
    nb = len(bpts)
    rows = []
    orbits = [(p, z[i]) for i, p in enumerate(bpts)]
    k = nb
    for kind in types:
        w = z[k]
        k += 1
        if kind == "O":
            orbits.append((np.zeros(3), w))
            continue
        na = dict((t[0], t[2]) for t in TYPES)[kind]
        d, _ = direction(kind, z[k + 1:k + 1 + na])
        orbits.append((np.sin(z[k]) * d, w))
        k += 1 + na
    for p, total in orbits:
        a = -np.sort(-np.abs(p))
        a[a < 1e-9] = 0
        if a[0] - a[1] < 1e-9:
            a[0] = a[1] = (a[0] + a[1]) / 2
        if a[1] - a[2] < 1e-9:
            a[1] = a[2] = (a[1] + a[2]) / 2
        images = sorted({tuple(float(s * v) + 0.0 for s, v in zip(sg, a[list(pm)])) for pm in PERMS for sg in SIGNS})
        rows += [list(im) + [float(total / len(images))] for im in images]
    return rows


def search(n, out, seconds, tries, slack):
    sys_ = System(n)
    bpts, bcount = boundary_orbits(n)
    bvals = sys_.values(bpts)[0]
    M, nb = len(sys_.t), len(bpts)
    start = time.time()
    rng = np.random.default_rng(n)
    todo = structures(M, nb, slack)
    print("degree", n, "equations", M, "boundary nodes", int(bcount.sum()), "structures", len(todo), flush=True)
    for trial in range(tries):
        for nodes, unk, counts in todo:
            if time.time() - start > seconds:
                return None
            types = [t[0] for t, c in zip(TYPES, counts) for _ in range(c)]
            z, err = solve(sys_, types, bvals, start_vector(sys_, types, nb, rng))
            X = usable(sys_, types, bpts, bcount, z) if err < 1e-12 else None
            if X is None:
                continue
            command = "python code/ball_sbp_collocated.py --degree %d --out results" % n
            save(n, out, types, X, n, command)
            print("found", n, len(X), dict((t[0], c) for t, c in zip(TYPES, counts) if c), "time %.1f" % (time.time() - start), flush=True)
            return len(X)
    return None


def start_vector(sys_, types, nb, rng):
    """Random start: boundary weights, then per interior orbit weight, radius and direction angles."""
    mean = sys_.t[0] / (nb + len(types))
    z = [mean * rng.uniform(0.1, 1.0, nb)]
    for kind in types:
        v = mean * rng.uniform(0.1, 1.4)
        if kind == "O":
            z.append([v])
        else:
            na = dict((t[0], t[2]) for t in TYPES)[kind]
            z.append(np.r_[v, np.arcsin(min(rng.uniform() ** (1 / 3), 0.97)), rng.uniform(0, np.pi / 4, na)])
    return np.concatenate(z)


def blocks(types, nb):
    """Slice of every interior orbit in the unknown vector."""
    out, k = [], nb
    for kind in types:
        size = 1 if kind == "O" else 2 + dict((t[0], t[2]) for t in TYPES)[kind]
        out.append(slice(k, k + size))
        k += size
    return out


def usable(sys_, types, bpts, bcount, z):
    """All nodes of a solution if weights are positive and nodes distinct and inside the ball, else None."""
    X = np.array(expand(types, z, bpts, bcount))
    r = np.linalg.norm(X[:, :3], axis=1)
    if len(np.unique(np.round(X[:, :3], 8), axis=0)) != len(X) or X[:, 3].min() < 1e-10:
        return None
    if not np.all((r < 1 - 1e-6) | (np.abs(r - 1) < 1e-12)):
        return None
    if np.abs(sys_.values(X[:, :3])[0] @ X[:, 3] - sys_.t).max() > 1e-12:
        return None
    return X


def eliminate(n, out, seconds, factor, seed, source):
    """Solve with more orbits than needed, then delete orbits one at a time and solve again."""
    sys_ = System(n)
    bpts, bcount = boundary_orbits(n)
    bvals = sys_.values(bpts)[0]
    M, nb = len(sys_.t), len(bpts)
    start = time.time()
    rng = np.random.default_rng(seed)
    # share of the unknowns per orbit type, about the share of general orbits in a rule of this degree
    need = factor * (M - nb)
    types = ["O"]
    for kind, share, cost in (("A1", 0.07, 2), ("A2", 0.07, 2), ("A3", 0.07, 2), ("B", 0.18, 3), ("C", 0.28, 3), ("D", 0.33, 4)):
        types += [kind] * max(1, int(round(share * need / cost)))
    best = None
    attempt = 0
    while best is None and time.time() - start < 0.6 * seconds:
        attempt += 1
        z = start_vector(sys_, types, nb, rng)
        z, err = solve(sys_, types, bvals, z, 400)
        X = usable(sys_, types, bpts, bcount, z) if err < 1e-12 else None
        if X is not None:
            best = (list(types), z, X)
            print("degree", n, "start", attempt, "nodes", len(X), "time %.0f" % (time.time() - start), flush=True)
    if best is None:
        return None
    save(n, out, best[0], best[2], seed, source)
    improved = True
    while improved and time.time() - start < seconds:
        improved = False
        types, z, X = best
        sl = blocks(types, nb)
        size = dict((t[0], t[1]) for t in TYPES)
        for rest, z0 in moves(types, z, nb):
            if time.time() - start > seconds:
                break
            for retry in range(3):
                z1 = z0.copy()
                if retry:
                    z1 *= 1 + 0.05 * retry * rng.uniform(-1, 1, len(z0))
                z1, err = solve(sys_, rest, bvals, z1, 1500, 0.97)
                X1 = usable(sys_, rest, bpts, bcount, z1) if err < 1e-12 else None
                if X1 is not None:
                    break
            if X1 is not None:
                best = (rest, z1, X1)
                improved = True
                print("degree", n, "nodes", len(X1), "time %.0f" % (time.time() - start), flush=True)
                save(n, out, rest, X1, seed, source)
                break
    return len(best[2])


def moves(types, z, nb):
    """Smaller orbit structures next to a solution: one orbit deleted, or moved to a more symmetric position."""
    size = dict((t[0], t[1]) for t in TYPES)
    sl = blocks(types, nb)
    out = []
    for i, kind in enumerate(types):
        weight = z[sl[i].start]
        rest = types[:i] + types[i + 1:]
        z0 = np.delete(z, np.r_[sl[i]])
        out.append((weight * np.sqrt(size[kind]), rest, z0))
        if kind == "O":
            continue
        s = z[sl[i]][1]
        d = -np.sort(-np.abs(direction(kind, z[sl[i]][2:])[0]))
        targets = []
        if kind == "D":
            # to C (two equal coordinates) or B (one zero)
            targets.append(("B", [np.arctan2(d[1], d[0])], d[2]))
            for a, c, dist in (((d[0] + d[1]) / 2, d[2], (d[0] - d[1]) / 2), ((d[1] + d[2]) / 2, d[0], (d[1] - d[2]) / 2)):
                targets.append(("C", [np.arctan2(c, np.sqrt(2) * a)], dist))
        elif kind in ("B", "C"):
            targets.append(("A1", [], np.hypot(d[1], d[2])))
            targets.append(("A2", [], np.hypot(d[0] - d[1], d[2]) / np.sqrt(2)))
            targets.append(("A3", [], np.hypot(d[0] - d[1], d[1] - d[2]) / np.sqrt(2)))
        elif "O" not in types:
            targets.append(("O", None, abs(np.sin(s))))
        for new, angles, dist in targets:
            block = [weight] if new == "O" else [weight, s] + angles
            z1 = np.r_[z0[:nb], block, z0[nb:]]
            out.append((weight * size[kind] * dist + 1e-9, [new] + rest, z1))
    out.sort(key=lambda m: m[0])
    return [(m[1], m[2]) for m in out]


def save(n, out, types, X, seed, command):
    name = "CA-B3-%02d-%d-PI-SBP" % (n, len(X))
    rule = {"id": name, "family": "boundary_collocated", "domain": "ball", "dimension": 3, "degree": n, "points": len(X),
            "quality": "PI", "symmetry": "full", "origin": "found",
            "method": "Octahedral boundary-collocated PI rule on the unit ball: Lebedev nodes fixed on the sphere with free volume weights, "
                      "%d interior orbits solved by Levenberg-Marquardt on the invariant moments" % len(types),
            "author": "Claude (AI-assisted)", "reproduce": {"script": "code/ball_sbp_collocated.py", "seed": seed, "command": command},
            "nodes": [[float(v) for v in row] for row in X]}
    out.mkdir(parents=True, exist_ok=True)
    (out / (name + ".json")).write_text(json.dumps(rule, indent=1) + "\n", encoding="utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--tries", type=int, default=200)
    ap.add_argument("--slack", type=int, default=3)
    ap.add_argument("--eliminate", action="store_true", help="start with more orbits and delete them one at a time")
    ap.add_argument("--factor", type=float, default=1.5, help="initial unknowns per equation for --eliminate")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for n in a.degree:
        if a.eliminate:
            command = "python code/ball_sbp_collocated.py --degree %d --eliminate --factor %g --seed %d --out results" % (n, a.factor, a.seed)
            found = eliminate(n, a.out, a.seconds, a.factor, a.seed, command)
        else:
            found = search(n, a.out, a.seconds, a.tries, a.slack)
        if found is None:
            print("degree", n, "no rule found", flush=True)


if __name__ == "__main__":
    main()
