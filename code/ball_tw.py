"""Centrally symmetric rules on the unit ball with theoretical weights (weights fixed by the nodes).

A node x of the ball is the vertical projection of a point of the upper half of the unit 3-sphere, (x, s) with
s = sqrt(1 - |x|^2).  Evenly spread points of the half 3-sphere give the density 1/s in the ball, so the theoretical
weight of a node is  w_i = W s_i / sum_j s_j  (W = 4 pi / 3, the sum over all nodes); it is the ball analogue of the
Chebyshev weight prod sqrt(1 - x_k^2) of the cube.  Only the nodes are unknown, one node of each pair +-x as three angles
(s = cos a, x = sin a (sin b cos c, sin b sin c, cos b)); only the moments with an even degree sum are equations.

    python code/ball_tw.py DEGREE N1,N2,... [--out DIR]

Start: nearly uniform points of the half 3-sphere (Riesz energy), then the nodes of the smallest s are removed down to
each target N; a target that does not solve is skipped.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ball_central_search as bc

VOLUME = 4.0 * math.pi / 3.0


def nodes_from_angles(p):
    n = len(p) // 3
    a, b, c = p[:n], p[n:2 * n], p[2 * n:]
    X = np.stack([np.sin(a) * np.sin(b) * np.cos(c), np.sin(a) * np.sin(b) * np.sin(c), np.sin(a) * np.cos(b)], axis=1)
    return X, np.cos(a)


def angles_from_nodes(X):
    r = np.linalg.norm(X, axis=1)
    a = np.arcsin(np.clip(r, 0, 1))
    b = np.arccos(np.clip(X[:, 2] / np.maximum(r, 1e-300), -1, 1))
    c = np.arctan2(X[:, 1], X[:, 0])
    return np.concatenate([a, b, c])


class TW:
    def __init__(self, sysm):
        self.s = sysm
        self.scale = None

    def rj(self, p, jac=True):
        sm = self.s
        d = sm.deg
        n = len(p) // 3
        a, b, c = p[:n], p[n:2 * n], p[2 * n:]
        X, s = nodes_from_angles(p)
        Px, Dx = bc.leg_eval(X[:, 0], d)
        Py, Dy = bc.leg_eval(X[:, 1], d)
        Pz, Dz = bc.leg_eval(X[:, 2], d)
        F = Px[sm.ia] * Py[sm.ib] * Pz[sm.ic]
        if self.scale is None:
            self.scale = 1.0 / np.maximum(np.abs(F).max(axis=1), 1e-300)
        sc = self.scale[:, None]
        S = s.sum()
        A = (F * s).sum(1)
        r = (A / S - sm.t) * self.scale
        if not jac:
            return r
        dFx = Dx[sm.ia] * Py[sm.ib] * Pz[sm.ic]
        dFy = Px[sm.ia] * Dy[sm.ib] * Pz[sm.ic]
        dFz = Px[sm.ia] * Py[sm.ib] * Dz[sm.ic]
        sa, ca, sb, cb, sc_, cc = np.sin(a), np.cos(a), np.sin(b), np.cos(b), np.sin(c), np.cos(c)
        # dX/da, dX/db, dX/dc
        dXa = np.stack([ca * sb * cc, ca * sb * sc_, ca * cb], axis=1)
        dXb = np.stack([sa * cb * cc, sa * cb * sc_, -sa * sb], axis=1)
        dXc = np.stack([-sa * sb * sc_, sa * sb * cc, np.zeros(n)], axis=1)
        J = np.empty((len(r), 3 * n))
        for col, dX, ds in ((0, dXa, -sa), (1, dXb, 0 * a), (2, dXc, 0 * a)):
            dF = dFx * dX[:, 0] + dFy * dX[:, 1] + dFz * dX[:, 2]
            Jc = (dF * s + F * ds) / S - np.outer(A, ds) / S ** 2
            J[:, col * n:(col + 1) * n] = Jc * sc
        return r, J


def lm(tw, p, iters=150, tol=1e-13):
    r, J = tw.rj(p)
    lam = 1e-2
    n = len(p) // 3
    lo = np.concatenate([np.full(n, 1e-4), np.full(n, 0.0), np.full(n, -10.0)])
    hi = np.concatenate([np.full(n, math.pi / 2 - 1e-4), np.full(n, math.pi), np.full(n, 10.0)])
    for it in range(iters):
        if np.abs(r).max() < tol:
            break
        H = J.T @ J
        g = J.T @ r
        ok = False
        for _ in range(30):
            try:
                step = np.linalg.solve(H + lam * (np.diag(np.diag(H)) + 1e-14 * np.eye(len(p))), -g)
            except np.linalg.LinAlgError:
                lam *= 4
                continue
            pn = np.clip(p + step, lo, hi)
            rn = tw.rj(pn, jac=False)
            if rn @ rn < r @ r:
                p = pn
                r, J = tw.rj(p)
                lam = max(lam / 4, 1e-14)
                ok = True
                break
            lam *= 4
        if not ok:
            break
    return p, r


def grid_angles(pairs):
    """equal-measure grid on the half 3-sphere (z >= 0 half of the ball): a from sin^2, cos b uniform, c uniform; at least `pairs` points"""
    best = None
    for na in range(2, 40):
        for nb in range(2, 40):
            for nc in range(2, 60):
                cnt = na * nb * nc
                if cnt >= pairs:
                    cost = cnt / pairs + 0.05 * (abs(nb - na) + abs(nc - 2 * na))
                    if best is None or cost < best[0]:
                        best = (cost, na, nb, nc)
    _, na, nb, nc = best
    from scipy.optimize import brentq
    al = np.array([brentq(lambda x, u=(i + 0.5) / na: (x - math.sin(x) * math.cos(x)) / (math.pi / 2) - u, 0, math.pi / 2) for i in range(na)])
    be = np.arccos(1 - (np.arange(nb) + 0.5) / nb)
    ga = (np.arange(nc) + 0.5) * 2 * math.pi / nc
    A, B, C = np.meshgrid(al, be, ga, indexing="ij")
    return np.concatenate([A.ravel(), B.ravel(), C.ravel()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("degree", type=int)
    ap.add_argument("targets")
    ap.add_argument("--out", default="/tmp/tw")
    ap.add_argument("--start", type=float, default=0, help="start nodes as factor times Z (default: first target)")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--step", type=float, default=0.03)
    ap.add_argument("--iters", type=int, default=150)
    a = ap.parse_args()
    deg = a.degree
    sysm = bc.System(deg - 1 if deg % 2 else deg)
    tw = TW(sysm)
    Z = math.ceil(math.comb(deg + 3, 3) / 4)
    targets = [int(x) for x in a.targets.split(",")]
    f0 = a.start or max(targets) / Z
    if a.grid:
        p0 = grid_angles(max(targets) // 2)
        X0 = np.zeros((len(p0) // 3, 3))
    else:
        X0, _ = bc.s3_start(deg, f0)
        p0 = angles_from_nodes(X0)
    Xs, ss = nodes_from_angles(p0)
    order = np.argsort(-ss)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("equations", len(sysm.B), "Z", Z, "start nodes", 2 * len(X0), flush=True)
    if a.chain:
        # warm chain: solve the largest target from the start, then remove the lightest pairs from the last solution
        k = max(targets) // 2
        keep = np.sort(order[:k])
        n0 = len(X0)
        p = np.concatenate([p0[:n0][keep], p0[n0:2 * n0][keep], p0[2 * n0:][keep]])
        p, r = lm(TW(sysm), p, a.iters)
        tw = TW(sysm)
        good = None
        step = a.step
        while np.abs(r).max() < 1e-12:
            X, s_ = nodes_from_angles(p)
            w = s_ / (2 * s_.sum())
            print("N %d ok wmin %.2e" % (2 * len(w), w.min()), flush=True)
            bc.write_rule(out / ("ball_tw_%d_%d.json" % (deg, 2 * len(w))), X, w, deg)
            good = p
            while True:
                n = len(p) // 3
                kk = max(1, int(n * step))
                dropped = np.sort(np.argsort(-s_)[: n - kk])
                pn = np.concatenate([good[:n][dropped], good[n:2 * n][dropped], good[2 * n:][dropped]])
                tw = TW(sysm)
                pn, rn = lm(tw, pn, a.iters)
                if np.abs(rn).max() < 1e-12:
                    p, r = pn, rn
                    break
                if kk == 1:
                    r = rn
                    break
                step = max(step / 2, 1.0 / n)
        print("chain ends at", 2 * (len(good) // 3) if good is not None else None)
        return
    for N in targets:
        k = N // 2
        keep = np.sort(order[:k])
        n0 = len(X0)
        p = np.concatenate([p0[:n0][keep], p0[n0:2 * n0][keep], p0[2 * n0:][keep]])
        t0 = time.time()
        p, r = lm(tw, p, a.iters)
        res = np.abs(r).max()
        X, s = nodes_from_angles(p)
        w = s / (2 * s.sum())
        print("N %d res %.2e wmin %.2e t=%.0fs" % (2 * len(w), res, w.min(), time.time() - t0), flush=True)
        if res < 1e-12:
            bc.write_rule(out / ("ball_tw_%d_%d.json" % (deg, 2 * len(w))), X, w, deg)


if __name__ == "__main__":
    main()
