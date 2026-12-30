"""D2 cylinder orbit reduction from a symmetric disk times Gauss-Legendre product."""

import argparse, math, sys, time, shlex
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
import rotsolve as r
from cylinder_sym_high import Basis
from round_volume_warm import verify
from rule_io import load_rule, dumps_rule
from types import SimpleNamespace


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--disk", required=True)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--seconds", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261230)
    a = ap.parse_args()
    t0 = time.monotonic()
    rng = np.random.default_rng(a.seed)
    disk = load_rule(a.disk)
    X = np.array(disk["nodes"])
    W = np.array(disk["weights"])
    reps = {}
    for (x, y), w in zip(X, W):
        x, y = abs(x), abs(y)
        key = (round(x, 12), round(y, 12))
        reps[key] = (x, y, w)
    z, zw = roots_legendre((a.degree + 2) // 2)
    groups = {
        s: []
        for s in ("gen", "ringA", "ringB", "eqgen", "eqA", "eqB", "axis", "origin")
    }
    for x, y, w in reps.values():
        radial = np.hypot(x, y)
        theta = np.arctan2(y, x)
        for h, wh in zip(z, zw):
            if h < -1e-14:
                continue
            equ = abs(h) < 1e-14
            if radial < 1e-14:
                t = "origin" if equ else "axis"
            elif abs(y) < 1e-12:
                t = "eqA" if equ else "ringA"
            elif abs(x) < 1e-12:
                t = "eqB" if equ else "ringB"
            else:
                t = "eqgen" if equ else "gen"
            groups[t].append(
                [
                    np.arcsin(radial),
                    np.arcsin(h),
                    theta,
                    np.sqrt(w * wh / (2 * math.pi)),
                ]
            )
    counts = [(t, len(q)) for t, q in groups.items()]
    Q = np.array([p for q in groups.values() for p in q])
    s = r.Structure("cylinder", 2, True, True, counts)
    b = Basis(a.degree, 2)
    u = np.r_[Q[s.ir, 0], Q[s.iz, 1], Q[s.it, 2], Q[:, 3]]

    def save(s, u):
        X, ix = s.nodes(u)
        W = r.split(s, u, False)[ix, 3] ** 2 * 2 * math.pi
        ok, mono, margin = verify("cylinder", a.degree, np.asarray(X), W)
        print("candidate", s.N, ok, mono, margin, flush=True)
        if not ok:
            return
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        rid = f"CA-Y3-{a.degree:02d}-{s.N}-PI-MSYM"
        d = dict(
            id=rid,
            family="minimal_fully_symmetric",
            domain="cylinder",
            dimension=3,
            degree=a.degree,
            points=s.N,
            quality="PI",
            origin="found",
            status="numerical",
            author="ChatGPT (AI-assisted)",
            method=f"D2 axial mirrors and horizontal reflection, product of {disk['id']} and Gauss-Legendre, orbit deletion with stable Jacobi-Legendre invariant moments.",
            reproduce=dict(
                script="code/cylinder_d2_product.py",
                seed=a.seed,
                command="python code/cylinder_d2_product.py "
                + shlex.join(sys.argv[1:]),
            ),
            nodes=X,
            weights=W.tolist(),
            residual_reported=mono,
        )
        (out / (rid + ".json")).write_text(dumps_rule(d))

    save(s, u)
    while time.monotonic() - t0 < a.seconds:
        p = r.split(s, u, False)
        S = len(s.orbits)
        rad, z, theta, _ = s.geometry(u)
        pos = np.c_[rad * np.cos(theta), rad * np.sin(theta), z]
        dd = np.linalg.norm(pos[:, None] - pos[None, :], axis=2)
        np.fill_diagonal(dd, np.inf)
        order = sorted(
            range(S), key=lambda i: p[i, 3] ** 2 * s.size[i] * dd[i].min() ** 1.5
        )
        changed = False
        for i in order:
            if time.monotonic() - t0 > a.seconds:
                break
            c = [(t, n - (t == s.orbits[i])) for t, n in s.counts]
            new = r.Structure("cylinder", 2, True, True, c)
            if new.nshape + len(new.orbits) < b.E:
                continue
            q = np.delete(p, i, axis=0)
            q[:, 3] /= np.sqrt(new.size @ q[:, 3] ** 2)
            warm = np.r_[q[new.ir, 0], q[new.iz, 1], q[new.it, 2], q[:, 3]]
            sol = r.solve(new, b, False, 4.0, warm)
            print("drop", s.N, new.N, i, bool(sol), flush=True)
            if sol and r.accept(
                "cylinder", a.degree, new, sol, False, SimpleNamespace(check=False)
            ):
                s, u = (new, sol[0])
                save(s, u)
                changed = True
                break
        if not changed:
            break


if __name__ == "__main__":
    main()
