"""Rules on the unit ball invariant under the group T_h (cyclic coordinate permutations and all sign changes, 24 maps).

Each orbit has 24 nodes (x, y, z) -> (s0 x_p0, s1 x_p1, s2 x_p2) with p a cyclic shift and s signs, one weight; unknown per orbit:
the point and v with w = v^2.  Equations: moments of the products of Legendre polynomials with an even degree sum
(the full list; those not invariant under T_h hold automatically).  Gauss-Newton with damping, deterministic start from a seed.

    python code/ball_th.py --degree 17 --orbits 15 --seeds 20
"""
import argparse
import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ball_central_search as bc

PERMS = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
SIGNS = list(itertools.product((1, -1), repeat=3))
IMAGES = [(p, s) for p in PERMS for s in SIGNS]


def nodes(O):
    out = []
    for p, s in IMAGES:
        out.append(np.stack([s[0] * O[:, p[0]], s[1] * O[:, p[1]], s[2] * O[:, p[2]]], axis=1))
    return out


class Th:
    def __init__(self, sysm):
        self.s = sysm
        self.scale = None

    def rj(self, O, v, jac=True):
        sm = self.s
        d = sm.deg
        m = len(O)
        imgs = nodes(O)
        R = np.zeros(len(sm.B))
        J = np.zeros((len(sm.B), 4 * m)) if jac else None
        for (p, s), Y in zip(IMAGES, imgs):
            Px, Dx = bc.leg_eval(Y[:, 0], d)
            Py, Dy = bc.leg_eval(Y[:, 1], d)
            Pz, Dz = bc.leg_eval(Y[:, 2], d)
            F = Px[sm.ia] * Py[sm.ib] * Pz[sm.ic]
            w = v * v
            R += F @ w
            if jac:
                dF = [Dx[sm.ia] * Py[sm.ib] * Pz[sm.ic], Px[sm.ia] * Dy[sm.ib] * Pz[sm.ic], Px[sm.ia] * Py[sm.ib] * Dz[sm.ic]]
                for c in range(3):
                    j = p[c]
                    J[:, j * m:(j + 1) * m] += dF[c] * (s[c] * w)
                J[:, 3 * m:] += F * (2 * v)
        R = R / 24.0 - sm.t
        if self.scale is None:
            self.scale = 1.0 / np.maximum(np.abs(sm.t) + 1e-3, 1e-3)
            self.scale = np.ones(len(R))
        r = R * self.scale
        if not jac:
            return r
        return r, J / 24.0 * self.scale[:, None]


def solve(th, O, v, iters=400, tol=1e-13):
    m = len(O)
    r, J = th.rj(O, v)
    f = float(r @ r)
    lam = 1e-3
    for it in range(iters):
        H = J.T @ J
        g = J.T @ r
        dg = np.maximum(np.diag(H), 1e-12)
        while True:
            try:
                step = -np.linalg.solve(H + lam * np.diag(dg), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            On = O + step[:3 * m].reshape(3, m).T
            nr = np.linalg.norm(On, axis=1, keepdims=True)
            On = On / np.maximum(nr, 1.0)
            vn = v + step[3 * m:]
            rn = th.rj(On, vn, jac=False)
            fn = float(rn @ rn)
            if fn < f:
                O, v, f = On, vn, fn
                lam = max(lam / 4, 1e-12)
                break
            lam *= 6
            if lam > 1e9:
                return O, v, f
        r, J = th.rj(O, v)
        if math.sqrt(f) < tol:
            break
    return O, v, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--orbits", type=int, required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--iters", type=int, default=300)
    a = ap.parse_args()
    deg = a.degree
    sysm = bc.System(deg - 1 if deg % 2 else deg)
    th = Th(sysm)
    Z = math.ceil(math.comb(deg + 3, 3) / 4)
    print("equations", len(sysm.B), "Z", Z, "nodes", 24 * a.orbits, "= %.2f Z" % (24 * a.orbits / Z), flush=True)
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        u = rng.normal(size=(a.orbits, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        rr = rng.random(a.orbits) ** (1 / 3)
        O = u * rr[:, None]
        v = np.full(a.orbits, math.sqrt(1.0 / (24 * a.orbits)))
        t0 = time.time()
        O, v, f = solve(th, O, v, a.iters)
        print("seed %d res %.2e t=%.0fs" % (seed, math.sqrt(f), time.time() - t0), flush=True)
        if math.sqrt(f) < 1e-11:
            print("FOUND", 24 * a.orbits, "wmin", (v * v).min(), flush=True)
            break


if __name__ == "__main__":
    main()
