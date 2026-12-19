"""Nested square rules without symmetry on the angle lattices R = 1, 3, 7, 15, 31, ...

Same chain as square_nested_d4_chain.py, but no symmetry: the nodes of the previous stage stay
exactly where they are (their weights are free), the other lattice points of the new stage start
on the lattice plus a small noise (--noise rows, drawn from a generator with the stored --seed, so
a run can be repeated exactly) and their positions are solved together with all weights.
For every stage the highest degree with a solution with weights above --wmin is searched,
starting at the counting limit (equations (d+1)(d+2)/2 <= unknowns).

  python code/square_nested_free_chain.py --stages 4 --noise 0.05 --seed 1 --out chain_free.json
"""
import argparse
import json
import math

import numpy as np
from numpy.polynomial import legendre as L
from scipy.optimize import least_squares

from square_nested_d4_chain import legendre_orthonormal, legendre_orthonormal_derivative


def new_lattice_points(R):
    """Angles (theta, phi) of the lattice points of R rows that are not points of the previous stage."""
    h = math.pi / (R + 1)
    pts = []
    for i in range(1, R + 1):
        for j in range(1, R + 1):
            if (i + j) % 2:
                continue
            if i % 2 == 0 and j % 2 == 0 and (i // 2 + j // 2) % 2 == 0:
                continue
            pts.append((i * h, j * h))
    return np.array(pts)


def pairs(deg):
    return [(a, b) for a in range(deg + 1) for b in range(deg + 1 - a)]


def solve_stage(fixed, new_xy, deg, maxit, w0=None):
    nf = len(fixed)
    nn = len(new_xy)
    pr = pairs(deg)
    A = np.array([a for a, b in pr])
    B = np.array([b for a, b in pr])
    if len(pr) > nf + 3 * nn:
        return None
    target = np.zeros(len(pr))
    target[0] = 2.0
    Pf = legendre_orthonormal(deg, fixed[:, 0])
    Qf = legendre_orthonormal(deg, fixed[:, 1])
    Mf = Pf[A] * Qf[B]

    def parts(z):
        return z[:nf], z[nf:nf + nn], z[nf + nn:nf + 2 * nn], z[nf + 2 * nn:]

    def res(z):
        wf, wn, x, y = parts(z)
        Px = legendre_orthonormal(deg, x)
        Py = legendre_orthonormal(deg, y)
        return Mf @ wf + (Px[A] * Py[B]) @ wn - target

    def jac(z):
        wf, wn, x, y = parts(z)
        Px = legendre_orthonormal(deg, x)
        Py = legendre_orthonormal(deg, y)
        Dx = legendre_orthonormal_derivative(deg, x)
        Dy = legendre_orthonormal_derivative(deg, y)
        return np.hstack([Mf, Px[A] * Py[B], wn[None, :] * Dx[A] * Py[B], wn[None, :] * Px[A] * Dy[B]])

    wstart = np.full(nf + nn, 4.0 / (nf + nn)) if w0 is None else np.maximum(np.asarray(w0, dtype=float), 1e-6)
    z0 = np.concatenate([wstart, new_xy[:, 0], new_xy[:, 1]])
    lo = np.concatenate([np.zeros(nf + nn), np.full(2 * nn, -0.9999)])
    hi = np.concatenate([np.full(nf + nn, np.inf), np.full(2 * nn, 0.9999)])
    sol = least_squares(res, z0, jac=jac, bounds=(lo, hi), method="trf", x_scale="jac",
                        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=maxit)
    wf, wn, x, y = parts(sol.x)
    return np.linalg.norm(sol.fun), min(wf.min(), wn.min()), wf, wn, np.column_stack([x, y])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", type=int, default=3)
    ap.add_argument("--noise", type=float, default=0.05, help="noise on the new nodes in rows (angle units h)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--wmin", type=float, default=1e-8)
    ap.add_argument("--warm", default=None, help="chain file of the symmetric run (square_nested_d4_chain.py --out): fixed nodes and start of the new nodes are taken from it")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    warm = json.load(open(args.warm)) if args.warm else None
    fixed = np.array([[0.0, 0.0]])
    log = [{"R": 1, "N": 1, "degree": 1, "nodes": [[0.0, 0.0, 4.0]]}]
    for stage in range(1, args.stages + 1):
        R = 2 ** (stage + 1) - 1
        h = math.pi / (R + 1)
        if warm:
            old_nodes = np.array(warm[stage]["nodes"])[:, :2] if stage == 1 else np.array(warm[stage - 1]["nodes"])[:, :2]
            fixed = np.array(warm[stage - 1]["nodes"])[:, :2]
            allp = np.array(warm[stage]["nodes"])[:, :2]
            keep = [k for k in range(len(allp)) if np.min(np.hypot(*(fixed - allp[k]).T)) > 1e-9]
            th = np.arccos(-allp[keep])
            th = th + args.noise * h * rng.standard_normal(th.shape)
        else:
            th = new_lattice_points(R)
            th = th + args.noise * h * rng.standard_normal(th.shape)
        th = np.clip(th, 0.01, math.pi - 0.01)
        new_xy = -np.cos(th)
        nf = len(fixed)
        nn = len(new_xy)
        deg = 1
        while (deg + 2) * (deg + 3) // 2 <= nf + 3 * nn:
            deg += 1
        found = None
        while deg > 0:
            out = solve_stage(fixed, new_xy, deg, args.maxit)
            if out is not None:
                r, wmin, wf, wn, pos = out
                print(f"R={R} N={nf + nn} deg={deg} residual={r:.1e} wmin={wmin:.2e}", flush=True)
                if r < args.tol and wmin > args.wmin:
                    found = (deg, wf, wn, pos)
                    break
            deg -= 1
        if found is None:
            print("no degree found")
            break
        deg, wf, wn, pos = found
        nodes = [[fixed[k, 0], fixed[k, 1], wf[k]] for k in range(nf)] + [[pos[k, 0], pos[k, 1], wn[k]] for k in range(nn)]
        log.append({"R": R, "N": nf + nn, "degree": deg, "wmin": float(min(wf.min(), wn.min())), "nodes": nodes,
                    "noise": args.noise, "seed": args.seed})
        print(f"==> R={R}: N={nf + nn}, degree {deg}", flush=True)
        fixed = np.vstack([fixed, pos])
        if args.out:
            json.dump(log, open(args.out, "w"))


if __name__ == "__main__":
    main()
