#!/usr/bin/env python3
"""Lattice starts and orbit removal for higher degrees on the spherical shell and the torus surface.

Starts near 1.12 x (moments / unknowns per node) from a rank-1 lattice (torus) or from radial Gauss layers
with spiral directions (shell), solves the invariant moment equations of code/orbit_domain_search.py with
Levenberg-Marquardt, then keeps deleting one orbit (small weight or close pair first) while the rest can be
solved again. Every improvement is written to --out; tools/orbit_domain_proof.py proves the result.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
import orbit_domain_search as S  # noqa: E402
import orbit_domain_proof as od  # noqa: E402

R = 2.0

def lm(sys_, z, N_orb, npar, iters):
    def state(z):
        w=z[npar:]**2
        f,J,A=sys_.evaluate(z[:npar],w)
        return f, np.hstack([J, A*(2*z[npar:])])
    f,J=state(z); cost=f@f; mu=1e-3; hist=[cost]
    for it in range(iters):
        H=J.T@J; g=J.T@f
        try: d=-np.linalg.solve(H+mu*np.eye(len(z)),g)
        except np.linalg.LinAlgError: break
        s=np.linalg.norm(d)
        cap=2.0 if isinstance(sys_, StableTorus) else 0.15*math.sqrt(len(z)/10)   # the shell needs short steps
        if s>cap: d*=cap/s
        f2,J2=state(z+d); c2=f2@f2
        if c2<cost:
            z,f,J,cost=z+d,f2,J2,c2; mu=max(mu/3,1e-11)
        else: mu*=5
        hist.append(cost)
        if cost<1e-24 or mu>1e8: break
        if it==150 and cost>1e-2: break
        if it>=250 and cost>0.6*hist[-100]: break
    if cost>1e-15: return None
    for _ in range(6):
        d=-np.linalg.lstsq(J,f,rcond=1e-12)[0]
        f2,J2=state(z+d)
        if not f2@f2<f@f: break
        z,f,J=z+d,f2,J2
    if np.abs(f).max()>(2e-11 if isinstance(sys_, StableTorus) else 1e-8): return None
    return z

class StableShell(S.Shell):
    """Same equations, built from Legendre products; monomials lose too many digits from about degree 20 on."""

    def __init__(self, n, group):
        super().__init__(n, group)
        self.group = group

    def mono(self, pts, grad=False):
        """Legendre products instead of monomials: the same invariant span, far better conditioned."""
        pw, dw = [], []
        for a in range(3):
            x = pts[:, a]
            v = [np.ones_like(x), x]
            d = [np.zeros_like(x), np.ones_like(x)]
            for i in range(1, self.n):
                v.append(((2 * i + 1) * x * v[i] - i * v[i - 1]) / (i + 1))
                d.append((2 * i + 1) * v[i] + d[i - 1])
            pw.append(np.array(v[:self.n + 1]))
            dw.append(np.array(d[:self.n + 1]))
        E = self.E
        f = [pw[a][E[:, a]] for a in range(3)]
        val = f[0] * f[1] * f[2]
        if not grad:
            return val, None
        return val, [dw[0][E[:, 0]] * f[1] * f[2], f[0] * dw[1][E[:, 1]] * f[2], f[0] * f[1] * dw[2][E[:, 2]]]


def refine(sy, z, K, steps=12):
    """Shell only: Newton steps with the residual of the exact monomial equations in extended precision."""
    L = np.longdouble
    eqs = od.shell_equations(sy.n, sy.group)
    col = {tuple(e): i for i, e in enumerate(sy.E)}
    C = np.zeros((len(eqs), len(sy.E)), L)
    target = np.zeros(len(eqs), L)
    for q, eq in enumerate(eqs):
        for c, e in eq:
            cf = L(c.numerator) / L(c.denominator)
            C[q, col[tuple(e)]] = cf
            m = od.shell_moment(e)
            target[q] += cf * L(m.numerator) / L(m.denominator) * L(6) / L(7)
    npar = len(z) - K
    size = np.array([t[0] for t in sy.types], L)
    z = z.astype(L)
    def residual(z):
        p = z[:npar].reshape(K, 4)
        r = L(0.75) + L(0.2499) * np.sin(p[:, 0])
        x = p[:, 1:] / np.sqrt((p[:, 1:] ** 2).sum(1))[:, None] * r[:, None]
        pw = [np.ones((sy.n + 1, K), L) for _ in range(3)]
        for a in range(3):
            for i in range(1, sy.n + 1):
                pw[a][i] = pw[a][i - 1] * x[:, a]
        val = pw[0][sy.E[:, 0]] * pw[1][sy.E[:, 1]] * pw[2][sy.E[:, 2]]
        return C @ (val @ (size * z[npar:] ** 2)) - target, x
    B = None
    for _ in range(steps):
        f, x = residual(z)
        zd = z.astype(float)
        w = zd[npar:] ** 2
        _, J, A = sy.evaluate(zd[:npar], w)
        J = np.hstack([J, A * (2 * zd[npar:])])
        d = -np.linalg.lstsq(J, sy.T @ f.astype(float), rcond=1e-15)[0]
        z2 = z + d
        f2, _ = residual(z2)
        if not np.abs(f2).max() < np.abs(f).max():
            break
        z = z2
    f, x = residual(z)
    return z, float(np.abs(f).max())


class StableTorus(S.Torus):
    """Same equations, but built from Chebyshev polynomials of (rho^2, z), which keeps high degrees well conditioned."""
    def __init__(self, n, m, group):
        eqs = od.torus_basis(n, m, group)
        pts, w = S.quadrature("torus", n)
        sw = np.sqrt(w / w.sum())
        count = {}
        for k, t, p, c in eqs:
            count[(k, t, c % 2)] = count.get((k, t, c % 2), 0) + 1
        self.blocks = []
        for (k, t, par), r in count.items():
            idx = [(j, c) for c in range(par, n - k + 1, 2) for j in range((n - k - c) // 2 + 1)]
            self.blocks.append((k, t, np.array([a for a, _ in idx]), np.array([b for _, b in idx]), r, None))
        for b, (k, t, J, C, r, _) in enumerate(self.blocks):
            phi = self.block(k, t, J, C, pts[:, 0], pts[:, 1])[0]
            U, sv, _ = np.linalg.svd(phi * sw, full_matrices=False)
            self.blocks[b] = (k, t, J, C, r, (U[:, :r] / sv[:r]).T)
        phi = self.values(pts[:, 0], pts[:, 1])[0]
        self.T = np.eye(len(phi))
        self.target = phi @ (w / w.sum())
        self.neq = len(eqs)
        self.n, self.m = n, m

    def block(self, k, t, J, C, u, v, grad=False):
        x = ((2 + np.cos(v)) ** 2 - 5) / 4
        z = np.sin(v)
        rk = ((2 + np.cos(v)) / 3) ** k
        jmax, cmax = J.max(), C.max()
        def cheb(y, top):
            val = [np.ones_like(y), y]
            der = [np.zeros_like(y), np.ones_like(y)]
            for i in range(2, top + 1):
                val.append(2 * y * val[-1] - val[-2])
                der.append(2 * val[-2] + 2 * y * der[-1] - der[-2])
            return np.array(val[:top + 1]), np.array(der[:top + 1])
        A, dA = cheb(x, jmax)
        B, dB = cheb(z, cmax)
        fu = np.cos(k * u) if t == 0 else np.sin(k * u)
        val = A[J] * B[C] * rk * fu
        if not grad:
            return val, None, None
        dfu = -k * np.sin(k * u) if t == 0 else k * np.cos(k * u)
        du = A[J] * B[C] * rk * dfu
        dx = -2 * (2 + np.cos(v)) * np.sin(v) / 4
        drk = k * ((2 + np.cos(v)) / 3) ** max(k - 1, 0) * (-np.sin(v) / 3)
        dv = (dA[J] * dx * B[C] * rk + A[J] * dB[C] * np.cos(v) * rk + A[J] * B[C] * drk) * fu
        return val, du, dv

    def values(self, u, v, grad=False):
        out = []
        for k, t, J, C, r, T in self.blocks:
            val, du, dv = self.block(k, t, J, C, u, v, grad)
            out.append((T @ val, T @ du if grad else None, T @ dv if grad else None))
        val = np.vstack([o[0] for o in out])
        if not grad:
            return val, None, None
        return val, np.vstack([o[1] for o in out]), np.vstack([o[2] for o in out])

def reduce(dom, sy, z, K, order, g, save, deadline):
    """Delete one orbit (small weight or close pair first) and re-solve from the remaining ones."""
    while time.time() < deadline:
        npar = len(z) - K
        per = npar // K
        p = z[:npar].reshape(K, per)
        w = z[npar:] ** 2
        pts = sy.expand(z[:npar], w, g)
        X = np.array([x for x, _ in pts])
        D = np.linalg.norm(X[:, None] - X[None], axis=2) + 10 * np.eye(len(X))
        near = D.min(1).reshape(K, -1).min(1)
        cand = list(dict.fromkeys([*np.argsort(w)[:6], *np.argsort(near)[:6]]))
        done = False
        for k in cand:
            keep = np.arange(K) != k
            sy.types = [t for i, t in enumerate(sy.types) if keep[i]]
            z0 = np.concatenate([p[keep].ravel(), np.abs(z[npar:][keep]) * math.sqrt(K / (K - 1))])
            z1 = lm(sy, z0, K - 1, per * (K - 1), 400)
            if (z1 is not None and (z1[per * (K - 1):] ** 2).min() > (1e-5 / (order * K) if dom == "torus" else 0)
                    and len(sy.expand(z1[:per * (K - 1)], z1[per * (K - 1):] ** 2, g)) == (K - 1) * order):
                z, K, done = z1, K - 1, True
                save(z, K)
                break
            sy.types = sy.types + [sy.types[-1]]
            if time.time() > deadline:
                break
        if not done:
            break
    return K * order

def lattice_groups(dom):
    out=[]
    if dom=='torus':
        for m,g in od.torus_groups(6):
            if len(g) in (1,2,4,6): out.append((m,g))
    else:
        for m,g in S.groups_of('shell'):
            if len(g) in (1,2,4,6,8): out.append((m,g))
    return sorted(out,key=lambda t:-len(t[1]))

def torus_start(K, rng, variant):
    # rank-1 lattice on the torus, v placed by the area measure
    i=np.arange(K)
    gold=[0.6180339887,0.7548776662,0.4142135624,0.7320508076][variant%4]
    a=(i+0.5)/K; b=(i*gold+0.13*variant)%1
    grid=np.linspace(0,2*math.pi,2001); cdf=(R*grid+np.sin(grid))/(R*2*math.pi)
    v=np.interp(a,cdf,grid); u=2*math.pi*b
    p=np.ravel(np.c_[u,v])
    if variant>=4: p=p+rng.normal(0,0.2,len(p))
    return p

def shell_start(sys_, K, rng, variant):
    # radial Gauss layers (weight r^2) with spiral directions on each
    layers=[2,3,4,5,6][variant%5]
    t,wt=np.polynomial.legendre.leggauss(layers)
    r=0.75+0.25*t; share=wt*r**2; share=share/share.sum()
    counts=np.maximum(1,np.round(share*K).astype(int))
    while counts.sum()>K: counts[np.argmax(counts)]-=1
    while counts.sum()<K: counts[np.argmax(share*K-counts)]+=1
    p=[]
    for l,(rr,c) in enumerate(zip(r,counts)):
        for i in range(c):
            z=1-(2*i+1)/c; phi=2*math.pi*((i*0.6180339887+0.37*l)%1)
            y=np.array([math.sqrt(1-z*z)*math.cos(phi), math.sqrt(1-z*z)*math.sin(phi), z])
            if variant>=5: y=rng.normal(size=3); y/=np.linalg.norm(y)
            p.append(math.asin(max(-0.999,min(0.999,(rr-0.75)/0.2499))))
            p.extend(y)
    return np.array(p)

def target(dom, n):
    if dom == "torus":
        return (math.comb(n + 3, 3) - math.comb(n - 1, 3)) / 3
    return math.comb(n + 3, 3) / 4


def run(dom, n, budget, out, orders=None):
    t0 = time.time()
    groups = lattice_groups(dom)
    if orders:
        every = od.torus_groups(16) if dom == "torus" else S.groups_of("shell")
        groups = sorted((t for t in every if len(t[1]) in orders), key=lambda t: orders.index(len(t[1])))
    rng = np.random.default_rng([7, n])
    systems = {}
    V = od.VOLUME[dom]
    N = int(target(dom, n) * (1.12 if dom == "torus" else 1.22)) + 2   # the shell needs more slack at the start
    while time.time() - t0 < budget:
        t1 = time.time()
        for variant in (range(10) if dom == "torus" else (4, 9, 2, 3, 0, 1)):
            for gi, (m, g) in enumerate(groups):
                if time.time() - t1 > budget / 4:
                    break
                order = len(g)
                if N % order:
                    continue
                K = N // order
                if gi not in systems:
                    try:
                        systems[gi] = StableTorus(n, m, g) if dom == "torus" else StableShell(n, g)
                    except ValueError:
                        systems[gi] = None
                sy = systems[gi]
                if sy is None or sy.neq > (3 if dom == "torus" else 4) * K:
                    continue
                if dom == "torus":
                    sy.build([(order, (None, None), 2, True)] * K)
                    p = torus_start(K, rng, variant)
                else:
                    sy.build([(order, np.eye(3), 3, True)] * K)
                    p = shell_start(sy, K, rng, variant)
                z = lm(sy, np.concatenate([p, np.full(K, 1 / math.sqrt(N))]), K, len(p), 800)
                if z is None:
                    continue
                w = z[len(p):] ** 2
                if dom == "torus" and w.min() < 1e-5 / N:     # the shell start has spare orbits, removed below
                    continue
                pts = sy.expand(z[:len(p)], w, g)
                X = np.array([x for x, _ in pts])
                if len(pts) != N or (np.linalg.norm(X[:, None] - X[None], axis=2) + 10 * np.eye(N)).min() < 1e-4:
                    continue

                def save(z2, K2):
                    if dom == "shell":
                        zr, residual = refine(sy, z2, K2)
                        if not residual < 6e-12:
                            return
                        z2 = zr.astype(float)
                    npar = len(z2) - K2
                    nodes = sy.expand(z2[:npar], z2[npar:] ** 2, g)
                    if min(w for _, w in nodes) < 1e-4 / len(nodes):
                        return                                      # a spare orbit is still in the rule
                    rule = {"degree": n, "points": len(nodes), "group_order": order,
                            "nodes": [[float(v) for v in x] + [float(V * wt)] for x, wt in nodes]}
                    (out / ("%s-pi-%02d-%d.json" % (dom, n, len(nodes)))).write_text(json.dumps(rule))
                    print("FOUND", dom, "degree", n, "N", len(nodes), "time", round(time.time() - t0), flush=True)

                save(z, K)
                return reduce(dom, sy, z, K, order, g, save, t0 + budget)
            if time.time() - t1 > budget / 4:
                break
        N += max(2, int(N * 0.08))
    print("degree", n, "nothing found up to N =", N, flush=True)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", choices=("shell", "torus"), required=True)
    ap.add_argument("--degrees", required=True, help="comma separated, e.g. 8,9")
    ap.add_argument("--seconds", type=float, default=700, help="per degree")
    ap.add_argument("--orders", help="symmetry group orders to try, e.g. 4,8 (useful for high degrees)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for n in (int(a) for a in args.degrees.split(",")):
        run(args.domain, n, args.seconds, args.out, [int(a) for a in args.orders.split(",")] if args.orders else None)


if __name__ == "__main__":
    main()
