"""Boundary-collocated D3h rules of the family boundary_collocated on the triangular prism.

Start boundary nodes: the atlas boundary-collocated triangle rule of degree 2 floor((n+1)/2) on both triangles (its edge
nodes are Gauss-Lobatto points) and, on the three squares, those edge points times Gauss-Lobatto points in z.  Their volume
weights are free, and boundary orbits are deleted as long as every face keeps a positive rule.  Interior orbits and all orbit weights are fitted by Levenberg-Marquardt to the D3h-invariant moments
(no step reduces a weight below 0.3 times its value, so weights stay positive).  The rule is solved with more orbits than
needed, then orbits are deleted or moved to a more symmetric position one at a time.

    python code/prism_sbp_collocated.py --degree 7 --out results
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import boundary_check

ROOT = Path(__file__).resolve().parents[1]
PERMS = list(itertools.permutations(range(3)))
# interior orbit types: (triangle part, z part): number of barycentric parameters and nodes
TRI = {"c": (0, 1), "m": (1, 3), "g": (2, 6)}
ZED = {"0": (0, 1), "z": (1, 2)}


def legendre(x, deg):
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
    """Orthonormal basis of the D3h invariants of degree <= n: S3-averaged Legendre products times P_2k(z)."""

    def __init__(self, n):
        self.n = n
        u, wu = np.polynomial.legendre.leggauss(n + 2)
        u, wu = (u + 1) / 2, wu / 2
        Q = np.array([(a, b * (1 - a)) for a in u for b in u])
        W = np.array([wa * wb * (1 - a) for a, wa in zip(u, wu) for wb in wu])
        self.T = []
        for k in range(n // 2 + 1):
            d = n - 2 * k
            B = self.raw(Q, d)[0]
            U, s, _ = np.linalg.svd(B * np.sqrt(2 * W), full_matrices=False)
            rank = sum((d - 2 * a) // 3 + 1 for a in range(d // 2 + 1))
            self.T.append((U[:, :rank] / s[:rank]).T)
        rows = [len(t) for t in self.T]
        self.t = np.zeros(sum(rows))
        # integrals over the prism: only the functions with k = 0 have one
        self.t[:rows[0]] = 2 * (self.T[0] @ self.raw(Q, n)[0] @ W)

    def raw(self, P, d):
        """S3 averages of P_i(2 l1 - 1) P_j(2 l2 - 1), i + j <= d, at the points P (m x 2), with x and y derivatives."""
        lam = np.c_[P, 1 - P.sum(1)]
        grad = np.array([[1.0, 0], [0, 1], [-1, -1]])
        idx = [(i, j) for i in range(d + 1) for j in range(d + 1 - i)]
        ia, ja = np.array([i for i, _ in idx]), np.array([j for _, j in idx])
        tab = [legendre(2 * lam[:, c] - 1, d) for c in range(3)]
        V = gx = gy = 0
        for p in PERMS:
            A, B = tab[p[0]], tab[p[1]]
            V = V + A[0][ia] * B[0][ja]
            da = 2 * A[1][ia] * B[0][ja]
            db = 2 * A[0][ia] * B[1][ja]
            gx = gx + da * grad[p[0]][0] + db * grad[p[1]][0]
            gy = gy + da * grad[p[0]][1] + db * grad[p[1]][1]
        return V / 6, gx / 6, gy / 6

    def values(self, P):
        """Values (M x m) and gradients (M x m x 3) at the points P (m x 3)."""
        z, dz = legendre(P[:, 2], self.n)
        V, G = [], []
        for k, T in enumerate(self.T):
            v, gx, gy = self.raw(P[:, :2], self.n - 2 * k)
            a, ax, ay = T @ v, T @ gx, T @ gy
            V.append(a * z[2 * k])
            G.append(np.stack([ax * z[2 * k], ay * z[2 * k], a * dz[2 * k]], -1))
        return np.vstack(V), np.vstack(G)


def lobatto(n):
    """Gauss-Lobatto points on [-1, 1], exact to degree >= n."""
    m = max(2, (n + 4) // 2)
    c = np.zeros(m)
    c[-1] = 1
    inner = np.polynomial.legendre.legroots(np.polynomial.legendre.legder(c))
    return np.r_[-1.0, np.sort(inner.real), 1.0]


def orbit_key(p):
    """Representative of a node under D3h."""
    lam = sorted(np.round([p[0], p[1], 1 - p[0] - p[1]], 9) + 0.0)
    return tuple(lam) + (round(abs(float(p[2])), 9),)


def images(p):
    lam = [p[0], p[1], 1 - p[0] - p[1]]
    out = {}
    for perm in PERMS:
        for s in (1, -1):
            q = (lam[perm[0]], lam[perm[1]], s * p[2])
            out[tuple(np.round(q, 9) + 0.0)] = q
    return [out[k] for k in sorted(out)]


def boundary_orbits(n):
    """Fixed boundary nodes as D3h orbits (list of representatives), and the triangle rule used."""
    deg = 2 * ((n + 1) // 2)
    folder = ROOT / "rules/atlas/sym/boundary_collocated/triangle"
    best = None
    for f in folder.glob("*.json"):
        r = json.loads(f.read_text(encoding="utf8"))
        X = np.array(r["nodes"])[:, :2]
        edge = np.sort(X[np.abs(X[:, 1]) < 1e-12, 0])
        if r["degree"] >= deg and 2 * len(edge) - 3 >= n and (best is None or len(X) < len(best[0])):
            best = (X, edge, r["id"])
    X, edge, name = best
    pts = [(x, y, 1.0) for x, y in X]
    for t in edge:
        for z in lobatto(n):
            pts.append((t, 0.0, z))
    orbits = {}
    for p in pts:
        orbits.setdefault(orbit_key(p), np.array(p))
    return list(orbits.values()), name


def point(kind, q):
    """Orbit representative and its derivatives with respect to the parameters q."""
    tri, zed = kind
    lam = np.zeros(3)
    der = []
    if tri == "c":
        xy, k = np.array([1 / 3, 1 / 3]), 0
    else:
        e = np.exp(np.clip(np.r_[q[0], q[0] if tri == "m" else q[1], 0.0], -25, 25))
        lam = e / e.sum()
        xy = lam[:2]
        J = np.diag(lam) - np.outer(lam, lam)
        cols = [J[:, 0] + J[:, 1]] if tri == "m" else [J[:, 0], J[:, 1]]
        der = [np.r_[c[:2], 0.0] for c in cols]
        k = len(cols)
    if zed == "0":
        z = 0.0
    else:
        z = np.sin(q[k])
        der.append(np.array([0, 0, np.cos(q[k])]))
    return np.r_[xy, z], der


def width(kind):
    return 1 + TRI[kind[0]][0] + ZED[kind[1]][0]


def size(kind):
    return TRI[kind[0]][1] * ZED[kind[1]][1]


def blocks(types, nb):
    out, k = [], nb
    for kind in types:
        out.append(slice(k, k + width(kind)))
        k += width(kind)
    return out


def residual(sys_, types, bvals, z):
    nb = bvals.shape[1]
    J = np.zeros((len(sys_.t), len(z)))
    R = -sys_.t + bvals @ z[:nb]
    J[:, :nb] = bvals
    if types:
        sl = blocks(types, nb)
        both = [point(kind, z[s][1:]) for kind, s in zip(types, sl)]
        V, G = sys_.values(np.array([b[0] for b in both]))
        for o, (s, (_, der)) in enumerate(zip(sl, both)):
            w = z[s.start]
            R += w * V[:, o]
            J[:, s.start] = V[:, o]
            for j, dp in enumerate(der):
                J[:, s.start + 1 + j] = w * (G[:, o, :] @ dp)
    return R, J


def solve(sys_, types, bvals, z, iters, patience):
    nb = bvals.shape[1]
    weights = np.r_[np.arange(nb), [s.start for s in blocks(types, nb)]].astype(int)
    R, J = residual(sys_, types, bvals, z)
    f = R @ R
    lam = 1e-3
    mark = f
    for it in range(iters):
        g = J.T @ R
        A = J.T @ J
        D = np.diag(A) + 1e-6
        while True:
            z2 = z - np.linalg.solve(A + lam * np.diag(D), g)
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
            if f > patience * mark:
                break
            mark = f
    return z, np.abs(R).max()


def expand(sys_, types, bpts, z):
    """All nodes (x, y, z, w) if weights are positive and nodes distinct, else None."""
    nb = len(bpts)
    orbits = [(p, z[i]) for i, p in enumerate(bpts)]
    orbits += [(point(kind, z[s][1:])[0], z[s.start]) for kind, s in zip(types, blocks(types, nb))]
    rows = []
    for p, total in orbits:
        im = images(p)
        rows += [[float(q[0]) + 0.0, float(q[1]) + 0.0, float(q[2]) + 0.0, float(total / len(im))] for q in im]
    X = np.array(rows)
    if len(np.unique(np.round(X[:, :3], 8), axis=0)) != len(X) or X[:, 3].min() < 1e-10:
        return None
    if np.abs(sys_.values(X[:, :3])[0] @ X[:, 3] - sys_.t).max() > 1e-12:
        return None
    return X


def collocated(X, n):
    """Positive rules on a triangle (degree 2 floor((n + 1) / 2)) and on every square face (degree n) exist."""
    P = X[:, :3]
    faces = [(P[np.abs(P[:, 2] - s) <= 1e-12][:, :2], "simplex", 2 * ((n + 1) // 2)) for s in (-1, 1)]
    for on, t in ((P[:, 0] <= 1e-12, P[:, 1]), (P[:, 1] <= 1e-12, P[:, 0]), (1 - P[:, 0] - P[:, 1] <= 1e-12, P[:, 0])):
        faces.append((np.c_[2 * t[on] - 1, P[on, 2]], "box", n))
    return all(len(F) and boundary_check.has_positive_rule(F, kind, 2, d) for F, kind, d in faces)


def moves(types, z, nb):
    """Smaller structures next to a solution: one orbit deleted, or moved to a more symmetric position."""
    out = []
    for i, (kind, s) in enumerate(zip(types, blocks(types, nb))):
        weight = z[s.start]
        q = z[s][1:]
        rest = types[:i] + types[i + 1:]
        z0 = np.delete(z, np.r_[s])
        out.append((weight * np.sqrt(size(kind)), rest, z0))
        tri, zed = kind
        k = TRI[tri][0]
        lam = point(kind, q)[0]
        lam = np.r_[lam[:2], 1 - lam[:2].sum()]
        targets = []
        if tri == "g":
            for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                mean = (lam[a] + lam[b]) / 2
                targets.append((("m", zed), [np.log(mean / lam[c])] + list(q[k:]), abs(lam[a] - lam[b])))
        if tri == "m":
            targets.append((("c", zed), list(q[k:]), np.abs(lam - 1 / 3).max()))
        if zed == "z":
            targets.append(((tri, "0"), list(q[:k]), abs(np.sin(q[k]))))
        for new, params, dist in targets:
            z1 = np.r_[z0[:nb], weight, params, z0[nb:]]
            out.append((weight * size(kind) * dist + 1e-9, [new] + rest, z1))
    out.sort(key=lambda m: m[0])
    return [(m[1], m[2]) for m in out]


def save(n, out, X, face, types, seed, command):
    name = "CA-W3-%02d-%d-PI-SBP" % (n, len(X))
    rule = {"id": name, "family": "boundary_collocated", "domain": "prism", "dimension": 3, "degree": n, "points": len(X),
            "quality": "PI", "symmetry": "full", "origin": "found",
            "method": "D3h boundary-collocated PI rule on the triangular prism: start boundary nodes from the triangle rule %s and Gauss-Lobatto "
                      "points, free volume weights, %d interior orbits solved by Levenberg-Marquardt on the invariant moments" % (face, len(types)),
            "author": "Claude (AI-assisted)", "reproduce": {"script": "code/prism_sbp_collocated.py", "seed": seed, "command": command},
            "nodes": [[float(v) for v in row] for row in X]}
    out.mkdir(parents=True, exist_ok=True)
    (out / (name + ".json")).write_text(json.dumps(rule, indent=1) + "\n", encoding="utf8")


def search(n, out, seconds, factor, seed):
    sys_ = System(n)
    bpts, face = boundary_orbits(n)
    bvals = sys_.values(np.array(bpts))[0]
    M, nb = len(sys_.t), len(bpts)
    start = time.time()
    rng = np.random.default_rng(seed)
    command = "python code/prism_sbp_collocated.py --degree %d --factor %g --seed %d --out results" % (n, factor, seed)
    need = factor * max(M - nb, M / 2)
    types = []
    for kind, share in ((("c", "0"), 0.02), (("c", "z"), 0.05), (("m", "0"), 0.08), (("m", "z"), 0.3), (("g", "0"), 0.12), (("g", "z"), 0.43)):
        count = int(round(share * need / width(kind)))
        types += [kind] * (min(count, 1) if kind[0] == "c" else max(count, 1 if need > 0 else 0))
    best = None
    while best is None and time.time() - start < 0.6 * seconds:
        mean = sys_.t[0] / (nb + len(types))
        z = [mean * rng.uniform(0.1, 1.0, nb)]
        for kind in types:
            q = list(rng.normal(0, 1.2, TRI[kind[0]][0]))
            if kind[1] == "z":
                q.append(np.arcsin(rng.uniform(0, 0.97)))
            z.append([mean * rng.uniform(0.1, 1.4)] + q)
        z, err = solve(sys_, types, bvals, np.concatenate(z), 400, 0.25)
        X = expand(sys_, types, bpts, z) if err < 1e-12 else None
        if X is not None and collocated(X, n):
            best = (list(types), z, X)
    if best is None:
        print("degree", n, "no rule found", flush=True)
        return
    improved = True
    while improved:
        types, z, X = best
        save(n, out, X, face, types, seed, command)
        print("degree", n, "nodes", len(X), "time %.0f" % (time.time() - start), flush=True)
        improved = False
        boundary = sorted(range(nb), key=lambda i: z[i])
        candidates = [(None, rest, z0) for rest, z0 in moves(types, z, nb)]
        candidates = [(i, types, np.delete(z, i)) for i in boundary] + candidates
        for drop, rest, z0 in candidates:
            if time.time() - start > seconds:
                break
            kept = bpts if drop is None else bpts[:drop] + bpts[drop + 1:]
            values = bvals if drop is None else np.delete(bvals, drop, axis=1)
            for retry in range(3):
                z1 = z0.copy()
                if retry:
                    z1 *= 1 + 0.05 * retry * rng.uniform(-1, 1, len(z0))
                z1, err = solve(sys_, rest, values, z1, 1500, 0.97)
                X1 = expand(sys_, rest, kept, z1) if err < 1e-12 else None
                if X1 is not None and not collocated(X1, n):
                    X1 = None
                if X1 is not None:
                    break
            if X1 is not None:
                best = (rest, z1, X1)
                bpts, bvals, nb = kept, values, len(kept)
                improved = True
                break


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--factor", type=float, default=2.0, help="initial unknowns per equation")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for n in a.degree:
        search(n, a.out, a.seconds, a.factor, a.seed)


if __name__ == "__main__":
    main()
