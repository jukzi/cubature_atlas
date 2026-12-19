"""Joint solve of a nested chain of square rules without symmetry: all levels at once.

Level k has N_k = 4 * 2^k nodes, the nodes of level k-1 are the first N_{k-1} nodes of level k.
All node positions (of the largest level) and one weight vector per level are unknowns; level k must
integrate all polynomials up to degree d_k exactly. Deterministic start: farthest-point placement.

  python code/square_joint_nested.py --degrees 3 4 6 --out joint.json
"""
import argparse
import json
import math

import numpy as np
from scipy.optimize import least_squares

from square_nested_d4_chain import legendre_orthonormal, legendre_orthonormal_derivative
from square_doubling_free_chain import place


def pairs(deg):
    return [(a, b) for a in range(deg + 1) for b in range(deg + 1 - a)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--degrees", type=int, nargs="+", required=True)
    ap.add_argument("--maxit", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    levels = len(args.degrees)
    sizes = [4 * 2 ** k for k in range(levels)]
    a = 1 / math.sqrt(3)
    xy = np.array([[sx * a, sy * a] for sx in (1, -1) for sy in (1, -1)])
    for k in range(1, levels):
        xy = np.vstack([xy, place(xy, len(xy))])
    nmax = sizes[-1]
    prs = [pairs(d) for d in args.degrees]
    total_eq = sum(len(p) for p in prs)
    nunk = 2 * nmax + sum(sizes)
    print(f"equations {total_eq}, unknowns {nunk}")
    if total_eq > nunk:
        raise SystemExit("more equations than unknowns")

    def split(z):
        x = z[:nmax]
        y = z[nmax:2 * nmax]
        ws = []
        o = 2 * nmax
        for n in sizes:
            ws.append(z[o:o + n])
            o += n
        return x, y, ws

    def res(z):
        x, y, ws = split(z)
        out = []
        for lvl, d in enumerate(args.degrees):
            n = sizes[lvl]
            Px = legendre_orthonormal(d, x[:n])
            Py = legendre_orthonormal(d, y[:n])
            A = np.array([p[0] for p in prs[lvl]])
            B = np.array([p[1] for p in prs[lvl]])
            m = (Px[A] * Py[B]) @ ws[lvl]
            m[0] -= 2.0
            out.append(m)
        return np.concatenate(out)

    def jac(z):
        x, y, ws = split(z)
        J = np.zeros((total_eq, nunk))
        row = 0
        o = 2 * nmax
        for lvl, d in enumerate(args.degrees):
            n = sizes[lvl]
            Px = legendre_orthonormal(d, x[:n])
            Py = legendre_orthonormal(d, y[:n])
            Dx = legendre_orthonormal_derivative(d, x[:n])
            Dy = legendre_orthonormal_derivative(d, y[:n])
            A = np.array([p[0] for p in prs[lvl]])
            B = np.array([p[1] for p in prs[lvl]])
            r = len(A)
            J[row:row + r, o:o + n] = Px[A] * Py[B]
            J[row:row + r, :n] = ws[lvl][None, :] * Dx[A] * Py[B]
            J[row:row + r, nmax:nmax + n] = ws[lvl][None, :] * Px[A] * Dy[B]
            row += r
            o += n
        return J

    z0 = np.concatenate([xy[:, 0], xy[:, 1]] + [np.full(n, 4.0 / n) for n in sizes])
    lo = np.concatenate([np.full(2 * nmax, -0.9999), np.zeros(sum(sizes))])
    hi = np.concatenate([np.full(2 * nmax, 0.9999), np.full(sum(sizes), np.inf)])
    z0[:2 * nmax] = np.clip(z0[:2 * nmax], -0.999, 0.999)
    sol = least_squares(res, z0, jac=jac, bounds=(lo, hi), method="trf", x_scale="jac",
                        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=args.maxit)
    x, y, ws = split(sol.x)
    print(f"degrees {args.degrees}: residual {np.linalg.norm(sol.fun):.1e}, smallest weights {[float(w.min()) for w in ws]}")
    if args.out:
        json.dump({"degrees": args.degrees, "x": x.tolist(), "y": y.tolist(), "weights": [w.tolist() for w in ws],
                   "residual": float(np.linalg.norm(sol.fun))}, open(args.out, "w"))


if __name__ == "__main__":
    main()
