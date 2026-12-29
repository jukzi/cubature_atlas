"""Interval proof of cubature rules on the circular cylinder (x^2 + y^2 <= 1, |z| <= 1) and the circular cone (x^2 + y^2 <= z^2,
0 <= z <= 1): domains "cylinder" and "cone".

The nodes (x, y, z) and weights are the unknowns of a Krawczyk test in ball arithmetic (python-flint) for the moment equations of all monomials
x^a y^b z^c of degree <= n (the exact integrals are rational multiples of pi).  The system is made square by keeping as many
unknowns free as there are equations (pivoted QR on the columns of the Jacobian at the stored numbers); the others stay at their stored
values.  An exact rule within the distance dist of the stored numbers exists if the Krawczyk operator maps the box into itself.
Whether the nodes lie inside the domain is only checked numerically (margin), as for every domain.
The residual bound of the stored numbers is evaluated exactly (ball arithmetic) for all monomials, relative to the volume; all monomials are
bounded by 1 on both domains.
"""
import math
from fractions import Fraction

import numpy as np

INF = float("inf")
RES_TOL = 1e-11
INSIDE_TOL = 1e-12
VOLUME = {"cylinder": 2.0 * math.pi, "cone": math.pi / 3.0}


def _dfact(k):
    r = 1
    while k > 1:
        r *= k
        k -= 2
    return r


def moment_over_pi(dom, a, b, c):
    """Exact rational q with  integral of x^a y^b z^c over the domain = q pi."""
    if a % 2 or b % 2:
        return Fraction(0)
    disk = Fraction(2 * _dfact(a - 1) * _dfact(b - 1), _dfact(a + b) * (a + b + 2))
    if dom == "cylinder":
        return Fraction(0) if c % 2 else disk * Fraction(2, c + 1)
    return disk / (a + b + c + 3)


def basis(n):
    return [(a, b, c) for a in range(n + 1) for b in range(n + 1 - a) for c in range(n + 1 - a - b)]


def prove(dom, n, Xq, Wq):
    from flint import arb, arb_mat, ctx
    from scipy.linalg import qr
    ctx.prec = 200
    N = len(Wq)
    X0 = np.array([[float(c) for c in p] for p in Xq])
    W0 = np.array([float(w) for w in Wq])
    exps = basis(n)
    M = len(exps)
    q = 4 * N
    if q < M:
        return dict(proved=False, mode="volume-krawczyk", reason="more equations (%d) than unknowns (%d)" % (M, q))
    pi = arb.pi()
    target = []
    for e in exps:
        m = moment_over_pi(dom, *e)
        target.append(arb(m.numerator) / m.denominator * pi)

    def jac_float():
        J = np.zeros((M, q))
        for m, e in enumerate(exps):
            xp = [X0[:, k] ** e[k] for k in range(3)]
            J[m, 3::4] = xp[0] * xp[1] * xp[2]
            for k in range(3):
                if e[k]:
                    g = e[k] * X0[:, k] ** (e[k] - 1)
                    for j in range(3):
                        if j != k:
                            g = g * xp[j]
                    J[m, k::4] = W0 * g
        return J

    J0 = jac_float()
    scale = np.abs(J0).max(axis=0)
    scale[scale == 0] = 1.0
    if q > M:
        _, _, piv = qr(J0 / scale, pivoting=True)
        free = sorted(int(i) for i in piv[:M])
    else:
        free = list(range(q))
    Jsf = J0[:, free]
    rs = np.abs(Jsf).max(axis=1)
    rs[rs == 0] = 1.0
    cs = np.abs(Jsf / rs[:, None]).max(axis=0)
    cs[cs == 0] = 1.0
    Jn = Jsf / rs[:, None] / cs[None, :]
    cond = np.linalg.cond(Jn)
    if cond > 1e13:
        return dict(proved=False, mode="volume-krawczyk", reason="Jacobian is numerically singular (condition %.1e)" % cond)
    Yf = (np.linalg.inv(Jn) / cs[:, None]) / rs[None, :]
    col = {c: k for k, c in enumerate(free)}

    def residual_and_jac(offsets, want_jac):
        f = [-t for t in target]
        Jm = [[arb(0)] * len(free) for _ in range(M)] if want_jac else None
        for i in range(N):
            P = [arb(float(X0[i, k])) + offsets.get(4 * i + k, 0) for k in range(3)]
            w = arb(float(W0[i])) + offsets.get(4 * i + 3, 0)
            pw = [[arb(1)] for _ in range(3)]
            for k in range(3):
                for _ in range(n):
                    pw[k].append(pw[k][-1] * P[k])
            for m, e in enumerate(exps):
                val = pw[0][e[0]] * pw[1][e[1]] * pw[2][e[2]]
                f[m] += w * val
                if want_jac:
                    if 4 * i + 3 in col:
                        Jm[m][col[4 * i + 3]] = val
                    for k in range(3):
                        if 4 * i + k in col and e[k]:
                            d = e[k] * pw[k][e[k] - 1]
                            for j in range(3):
                                if j != k:
                                    d = d * pw[j][e[j]]
                            Jm[m][col[4 * i + k]] = w * d
        return f, Jm

    f0, _ = residual_and_jac({}, False)
    Y = arb_mat([[arb(float(v)) for v in row] for row in Yf])
    step = Y * arb_mat(M, 1, f0)
    s_mid = np.array([abs(float(step[i, 0].mid())) for i in range(len(free))])
    radius = np.maximum(s_mid * 8, 1e-15)
    ok = False
    worst = INF
    for attempt in range(6):
        box = {c: arb(0, float(radius[k])) for k, c in enumerate(free)}
        f, Jb = residual_and_jac(box, True)
        Jm = arb_mat(Jb)
        eye = arb_mat(len(free), len(free), [1 if i == j else 0 for i in range(len(free)) for j in range(len(free))])
        K = -step + (eye - Y * Jm) * arb_mat(len(free), 1, [box[c] for c in free])
        ok = True
        worst = 0.0
        ext = np.zeros(len(free))
        for k in range(len(free)):
            lo, hi = float(K[k, 0].lower()), float(K[k, 0].upper())
            ext[k] = max(abs(lo), abs(hi))
            worst = max(worst, ext[k] / radius[k])
            if not ext[k] < radius[k]:
                ok = False
        if ok:
            break
        radius = np.maximum(radius * 4, ext * 2)
        if radius.max() > 1e-6:
            break
    if not ok:
        return dict(proved=False, mode="volume-krawczyk", reason="the Krawczyk operator does not map the box into itself (ratio %.2g)" % worst)
    rk = np.zeros(q)
    for k, c in enumerate(free):
        rk[c] = ext[k]
    dx = float(np.sqrt(rk[0::4] ** 2 + rk[1::4] ** 2 + rk[2::4] ** 2).max())
    dw = float(rk[3::4].max())
    pos = bool(float(W0.min()) - dw > 0)
    return dict(proved=True, mode="volume-krawczyk", dist=float(np.nextafter(max(dx, dw) * (1 + 1e-9), INF)), pos=pos, neg=False,
                inside=True, outside=False, equations=M, unknowns=q, weights_proved="P" if pos else "?",
                quality_proved="PI" if pos else "?I", dx=dx, dw=dw)


def stored_residual(dom, n, X0, W0):
    """Rigorous bound of max over all monomials of degree <= n of |sum w x^a - integral| / volume for the stored doubles."""
    from flint import arb, ctx
    ctx.prec = 200
    N = len(W0)
    xs = [[arb(float(c)) for c in p] for p in X0]
    ws = [arb(float(w)) for w in W0]
    pw = [[[arb(1)] for _ in range(3)] for _ in range(N)]
    for i in range(N):
        for k in range(3):
            for _ in range(n):
                pw[i][k].append(pw[i][k][-1] * xs[i][k])
    pi = arb.pi()
    worst = 0.0
    for a, b, c in basis(n):
        tot = arb(0)
        for i in range(N):
            tot += ws[i] * pw[i][0][a] * pw[i][1][b] * pw[i][2][c]
        qv = moment_over_pi(dom, a, b, c)
        d = (tot - arb(qv.numerator) / qv.denominator * pi).abs_upper()
        worst = max(worst, float(d) / VOLUME[dom])
    return float(np.nextafter(worst * (1 + 1e-9) + 1e-300, INF))


def margin(dom, X):
    rho = np.hypot(X[:, 0], X[:, 1])
    if dom == "cylinder":
        return float(min(1.0 - rho.max(), (1.0 - np.abs(X[:, 2])).min()))
    return float(min((X[:, 2] - rho).min(), (1.0 - X[:, 2]).min()))


def check(dom, n, Xq, Wq):
    """(stored, exist) in the form of tools/verify_rigorous.py."""
    X = np.array([[float(c) for c in p] for p in Xq])
    W = np.array([float(w) for w in Wq])
    marg = margin(dom, X)
    minw = min(Wq)
    quality = ("P" if minw > 0 else "N") + ("I" if marg >= -INSIDE_TOL else "O")
    base = dict(margin_exact=marg, minw_exact=float(minw), quality_exact=quality)
    try:
        ex = prove(dom, n, Xq, Wq)
    except (ArithmeticError, ValueError, ZeroDivisionError) as e:
        ex = dict(proved=False, mode="volume-krawczyk", reason=str(e))
    if not ex.get("proved"):
        return dict(res_bound=INF, res_ok=False, **base), ex
    res = stored_residual(dom, n, X, W)
    if marg < -INSIDE_TOL:
        ex["quality_proved"] = ex["weights_proved"] + "O"
    return dict(res_bound=res, res_ok=bool(res <= RES_TOL), **base), ex
