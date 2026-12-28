"""Search square rules on [-1,1]^2 whose nodes all carry the same weight 4/N (family equal_weights).

Symmetry modes: free (no symmetry), c2 (central: node pairs +-p), d4 (full square group: orbits of 8, 4 and 4 nodes).
Start: lattice of the centres of the m x m cells with a deterministic wobble (no seed). It is solved with
Levenberg-Marquardt (bounded to the square) in the orbit coordinates on the orthonormal Legendre moments that the
symmetry does not make zero; then orbits are removed (batches, then one at a time, closest neighbour first) and the
system is solved again from the previous solution, until it no longer converges.

Usage:
    python code/equal_weights_square.py --degree 9 --lattice 8 --sym c2 --out rules/atlas/asym/equal_weights/square
"""
import argparse
import os
import sys

import numpy as np
from tensor_moment_kernels import square_orbits,square_orbits_fast
from atlas_kernels import legendre as legendre_tables

TOL = 1e-14
TAG = "EQW"
S = (1.0, -1.0)
IMG = {
    "gen": [(sx, 0, 0, sy) for sx in S for sy in S] + [(0, sx, sy, 0) for sx in S for sy in S],  # (+-a,+-b),(+-b,+-a)
    "axis": [(sx, 0, 0, 0) for sx in S] + [(0, 0, sy, 0) for sy in S],
    "diag": [(sx, 0, sy, 0) for sx in S for sy in S],
    "c2": [(1, 0, 0, 1), (-1, 0, 0, -1)],
    "one": [(1, 0, 0, 1)],
}


def basis(degree, sym):
    out = []
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            if i + j == 0:
                continue
            if sym == "free" or (sym == "c2" and (i + j) % 2 == 0) or (sym == "d4" and i % 2 == 0 and j % 2 == 0 and i <= j):
                out.append((i, j))
    return out


def leg_tab(t, degree):
    return legendre_tables(t, degree, measure=2)


class Sys:
    def __init__(self, kinds, centre, degree, sym):
        self.kinds, self.centre, self.degree = kinds, centre, degree
        self.idx = basis(degree, sym)
        self.ii = np.array([i for i, _ in self.idx],dtype=int)
        self.jj = np.array([j for _, j in self.idx],dtype=int)
        o, c = [], []
        for k, kind in enumerate(kinds):
            for im in IMG[kind]:
                o.append(k)
                c.append(im)
        self.o = np.array(o, dtype=int)
        c = np.array(c, dtype=float)
        self.cxa, self.cxb, self.cya, self.cyb = c.T
        self.K = len(kinds)
        self.n = len(o) + (1 if centre else 0)
        if square_orbits_fast is not None:
            return
        n = len(o)
        self.Sa_x = np.zeros((n, self.K)); self.Sb_x = np.zeros((n, self.K))
        self.Sa_y = np.zeros((n, self.K)); self.Sb_y = np.zeros((n, self.K))
        r = np.arange(n)
        self.Sa_x[r, self.o] = self.cxa; self.Sb_x[r, self.o] = self.cxb
        self.Sa_y[r, self.o] = self.cya; self.Sb_y[r, self.o] = self.cyb

    def nodes(self, u):
        a, b = u[:self.K], u[self.K:]
        x = self.cxa * a[self.o] + self.cxb * b[self.o]
        y = self.cya * a[self.o] + self.cyb * b[self.o]
        if self.centre:
            x, y = np.append(x, 0.0), np.append(y, 0.0)
        return x, y

    def rj(self, u):
        a, b = u[:self.K], u[self.K:]
        x = self.cxa * a[self.o] + self.cxb * b[self.o]
        y = self.cya * a[self.o] + self.cyb * b[self.o]
        px, dx = leg_tab(x, self.degree)
        py, dy = leg_tab(y, self.degree)
        if square_orbits_fast is not None:
            r,jac=square_orbits(px,dx,py,dy,self.ii,self.jj,self.o,self.cxa,self.cxb,self.cya,self.cyb,self.K,self.n)
            if self.centre:
                c0=leg_tab(np.zeros(1),self.degree)[0][:,0]
                r+=c0[self.ii]*c0[self.jj]/self.n
            return r,jac
        r = (px[self.ii] * py[self.jj]).sum(axis=1)
        if self.centre:
            c0 = leg_tab(np.zeros(1), self.degree)[0][:, 0]
            r = r + c0[self.ii] * c0[self.jj]
        Jx = dx[self.ii] * py[self.jj]
        Jy = px[self.ii] * dy[self.jj]
        jac = np.hstack([Jx @ self.Sa_x + Jy @ self.Sa_y, Jx @ self.Sb_x + Jy @ self.Sb_y]) / self.n
        return r / self.n, jac

    def solve(self, u):
        from scipy.optimize import least_squares
        res = least_squares(lambda v: self.rj(v)[0], u, jac=lambda v: self.rj(v)[1], bounds=(-1, 1), method="trf",
                            xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=150)
        return res.x, float(np.abs(self.rj(res.x)[0]).max())


def lattice_orbits(m, sym):
    """Orbit kinds, parameters (a, b) and centre flag of the m x m cell-centre lattice."""
    c = (np.arange(m) + 0.5) / m * 2 - 1
    kinds, par = [], []
    centre = False
    for x in c:
        for y in c:
            if sym == "free":
                kinds.append("one"); par.append((x, y))
            elif sym == "c2":
                if x > 1e-12 or (abs(x) <= 1e-12 and y > 1e-12):
                    kinds.append("c2"); par.append((x, y))
                elif abs(x) <= 1e-12 and abs(y) <= 1e-12:
                    centre = True
            else:
                if x < -1e-12 or y < -1e-12 or y > x + 1e-12:
                    continue
                if abs(x) <= 1e-12:
                    centre = True
                elif abs(y) <= 1e-12:
                    kinds.append("axis"); par.append((x, 0.0))
                elif abs(x - y) <= 1e-12:
                    kinds.append("diag"); par.append((x, x))
                else:
                    kinds.append("gen"); par.append((x, y))
    return kinds, np.array(par, dtype=float), centre


def search(degree, m, sym, log=print):
    kinds, par, centre = lattice_orbits(m, sym)
    K = len(kinds)
    wob = 0.15 / m * np.sin(1.7 * np.arange(2 * K) ** 1.3 + 0.5)
    u = np.clip(np.concatenate([par[:, 0], par[:, 1]]) + wob, -1, 1)
    sy = Sys(kinds, centre, degree, sym)
    u, res = sy.solve(u)
    if res > TOL:
        return None
    best = (sy, u.copy())
    batch = max(1, K // 8)
    neq = len(basis(degree, sym))
    ncap = {"free": 2, "c2": 1, "d4": 1}[sym]
    while True:
        K = len(sy.kinds)
        x, y = sy.nodes(u)
        P = np.stack([x, y], 1)
        d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        np.fill_diagonal(d, 9)
        gap = np.array([d[np.where(sy.o == k)[0]].min() for k in range(K)])
        order = list(np.argsort(gap))
        ok = False

        def attempt(rem):
            keep = [k for k in range(K) if k not in rem]
            if not keep:
                return None
            kk = [sy.kinds[k] for k in keep]
            s2 = Sys(kk, sy.centre, degree, sym)
            if s2.n * ncap < neq:
                return None
            u2 = np.concatenate([u[:K][keep], u[K:][keep]])
            u3, res = s2.solve(u2)
            return (s2, u3) if res <= TOL else None

        while True:
            b = min(batch, K)
            got = attempt(set(order[:b]))
            if got:
                ok = True
                break
            if b == 1:
                break
            batch = max(1, b // 2)
        if not ok:
            for o in order[1:12]:
                got = attempt({o})
                if got:
                    ok = True
                    break
        if not ok:
            return best
        sy, u = got
        best = (sy, u.copy())
        log("N=%d ok" % sy.n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--lattice", type=int, required=True, help="m of the m x m cell-centre lattice start")
    ap.add_argument("--sym", choices=["free", "c2", "d4"], default="c2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    got = search(a.degree, a.lattice, a.sym)
    if got is None:
        print("no solution")
        return 1
    sy, u = got
    x, y = sy.nodes(u)
    nodes = [[float(p), float(q)] for p, q in zip(x, y)]
    n = len(nodes)
    margin = min(1 - abs(v) for p in nodes for v in p)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    from rule_io import write_rule
    rule = {
        "id": "CA-C2-%02d-%d-%s-%s" % (a.degree, n, "PI" if margin >= 0 else "PO", TAG),
        "family": "equal_weights", "domain": "square", "dimension": 2, "degree": a.degree, "points": n,
        "quality": "PI" if margin >= 0 else "PO", "symmetry": "none", "origin": "found",
        "author": "Claude (AI-assisted)", "status": "numerical",
        "method": "Equal weights 4/N. Symmetry %s; start: cell-centre lattice m x m, Levenberg-Marquardt on the Legendre moments in the orbit coordinates, then orbits are removed while the system stays solvable" % a.sym,
        "reproduce": {"script": "code/equal_weights_square.py", "seed": None, "command": "python " + " ".join(sys.argv)},
        "nodes": nodes, "weights": [4.0 / n] * n,
    }
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, rule["id"] + ".json")
    write_rule(path, rule)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
