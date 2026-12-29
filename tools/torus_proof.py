"""Interval proof of cubature rules on the torus surface (domain "torus", ring radius R = 2, tube radius 1).

The torus is the surface x = (R + cos v) cos u, y = (R + cos v) sin u, z = sin v.  Its area is 4 pi^2 R.  The polynomials of the
degree <= n restricted to it form the quotient of P_n by the multiples of the quartic  T = (x^2 + y^2 + z^2 + R^2 - 1)^2 - 4 R^2 (x^2 + y^2)
(leading term x^4), so the monomials x^a y^b z^c with a <= 3 and a + b + c <= n are a basis; a rule is exact for the degree n
if and only if it integrates these monomials exactly.

The proof is a Krawczyk test in ball arithmetic (python-flint) for the unknowns (u_i, v_i, w_i) of every node: the nodes are given by
angles, so they lie exactly on the torus.  The overdetermined / underdetermined system is made square by keeping as many unknowns free
as there are equations (pivoted QR on the columns of the Jacobian at the stored numbers), the others stay fixed at their stored values.
An exact rule within the distance dist of the stored numbers exists if the Krawczyk operator maps the box into itself.
The residual bound of the stored (Cartesian) numbers is relative to the area and measured for the monomials divided by their maximum
on the torus (3^(a+b)): sum |dw| + n / 3 * dx * sum w.
"""
import math
from fractions import Fraction

import numpy as np

R = 2
INF = float("inf")
RES_TOL = 1e-11
INSIDE_TOL = 1e-12
AREA = 4.0 * math.pi ** 2 * R


def _dfact(k):
    r = 1
    while k > 1:
        r *= k
        k -= 2
    return r


def moment_over_pi2(a, b, c):
    """Exact rational q with  integral of x^a y^b z^c over the torus = q pi^2."""
    if a % 2 or b % 2 or c % 2:
        return Fraction(0)
    ang = Fraction(_dfact(a - 1) * _dfact(b - 1), _dfact(a + b))
    n = a + b + 1
    tot = Fraction(0)
    for j in range(0, n + 1, 2):
        tot += math.comb(n, j) * Fraction(R) ** (n - j) * Fraction(_dfact(j - 1) * _dfact(c - 1), _dfact(j + c))
    return ang * tot * 4


def basis(n):
    return [(a, b, c) for a in range(4) for b in range(n + 1) for c in range(n + 1) if a + b + c <= n]


def angles(p):
    rho = math.hypot(p[0], p[1])
    return math.atan2(p[1], p[0]), math.atan2(p[2], rho - R)


def point(u, v):
    r = R + v.cos()
    return r * u.cos(), r * u.sin(), v.sin()


def prove(n, Xq, Wq):
    from flint import arb, arb_mat, ctx
    from scipy.linalg import qr
    ctx.prec = 200
    N = len(Wq)
    Xf = np.array([[float(c) for c in p] for p in Xq])
    Wf = np.array([float(w) for w in Wq])
    ang = np.array([angles(p) for p in Xf])
    exps = basis(n)
    M = len(exps)
    q = 3 * N
    if q < M:
        return dict(proved=False, mode="torus-krawczyk", reason="more equations (%d) than unknowns (%d)" % (M, q))
    pi2 = arb.pi() ** 2
    target = [arb(moment_over_pi2(*e).numerator) / moment_over_pi2(*e).denominator * pi2 for e in exps]
    Ea = np.array(exps)

    def jac_float(U, V, W):
        r = R + np.cos(V)
        x, y, z = r * np.cos(U), r * np.sin(U), np.sin(V)
        dx = np.stack([-r * np.sin(U), -np.sin(V) * np.cos(U), 0 * U], 1)
        dy = np.stack([r * np.cos(U), -np.sin(V) * np.sin(U), 0 * U], 1)
        dz = np.stack([0 * U, np.cos(V), 0 * U], 1)
        P = np.stack([x, y, z], 1)
        J = np.zeros((M, 3 * N))
        for m, e in enumerate(exps):
            val = x ** e[0] * y ** e[1] * z ** e[2]
            gx = e[0] * x ** max(e[0] - 1, 0) * y ** e[1] * z ** e[2]
            gy = e[1] * x ** e[0] * y ** max(e[1] - 1, 0) * z ** e[2]
            gz = e[2] * x ** e[0] * y ** e[1] * z ** max(e[2] - 1, 0)
            for t in range(2):
                J[m, t::3][:N] = W * (gx * dx[:, t] + gy * dy[:, t] + gz * dz[:, t])
            J[m, 2::3] = val
        return J

    U0, V0 = ang[:, 0], ang[:, 1]
    J0 = jac_float(U0, V0, Wf)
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
        return dict(proved=False, mode="torus-krawczyk", reason="Jacobian is numerically singular (condition %.1e)" % cond)
    Yf = (np.linalg.inv(Jn) / cs[:, None]) / rs[None, :]

    def exact_state(vec_arb):
        """arb values (u, v, w) of all nodes from the stored centre plus the offsets in vec_arb (dict free index -> arb)."""
        U = [arb(float(U0[i])) for i in range(N)]
        V = [arb(float(V0[i])) for i in range(N)]
        W = [arb(float(Wf[i])) for i in range(N)]
        for idx, val in vec_arb.items():
            i, t = divmod(idx, 3)
            if t == 0:
                U[i] = U[i] + val
            elif t == 1:
                V[i] = V[i] + val
            else:
                W[i] = W[i] + val
        return U, V, W

    def residual_and_jac(vec_arb, want_jac):
        U, V, W = exact_state(vec_arb)
        f = [-t for t in target]
        Jm = [[arb(0)] * len(free) for _ in range(M)] if want_jac else None
        col = {c: k for k, c in enumerate(free)}
        for i in range(N):
            x, y, z = point(U[i], V[i])
            r = R + V[i].cos()
            dpt = {0: (-r * U[i].sin(), r * U[i].cos(), arb(0)), 1: (-V[i].sin() * U[i].cos(), -V[i].sin() * U[i].sin(), V[i].cos())}
            xp = [[arb(1)], [arb(1)], [arb(1)]]
            for k, c in enumerate((x, y, z)):
                for _ in range(n):
                    xp[k].append(xp[k][-1] * c)
            for m, e in enumerate(exps):
                val = xp[0][e[0]] * xp[1][e[1]] * xp[2][e[2]]
                f[m] += W[i] * val
                if want_jac:
                    if 3 * i + 2 in col:
                        Jm[m][col[3 * i + 2]] = val
                    gx = e[0] * xp[0][e[0] - 1] * xp[1][e[1]] * xp[2][e[2]] if e[0] else arb(0)
                    gy = e[1] * xp[0][e[0]] * xp[1][e[1] - 1] * xp[2][e[2]] if e[1] else arb(0)
                    gz = e[2] * xp[0][e[0]] * xp[1][e[1]] * xp[2][e[2] - 1] if e[2] else arb(0)
                    for t in (0, 1):
                        if 3 * i + t in col:
                            d = dpt[t]
                            Jm[m][col[3 * i + t]] = W[i] * (gx * d[0] + gy * d[1] + gz * d[2])
        return f, Jm

    f0, _ = residual_and_jac({}, False)
    Y = arb_mat([[arb(float(v)) for v in row] for row in Yf])
    f0v = arb_mat(M, 1, f0)
    step = Y * f0v
    s_mid = np.array([abs(float(step[i, 0].mid())) for i in range(len(free))])
    radius = np.maximum(s_mid * 4, 1e-15) * 2
    # inflate the box until the operator maps it into itself (a few tries)
    for attempt in range(6):
        box = {c: arb(0, float(radius[k])) for k, c in enumerate(free)}
        f, Jb = residual_and_jac(box, True)
        Jm = arb_mat(Jb)
        I = arb_mat.eye(len(free)) if hasattr(arb_mat, "eye") else arb_mat(len(free), len(free), [1 if i == j else 0 for i in range(len(free)) for j in range(len(free))])
        C = I - Y * Jm
        offs = arb_mat(len(free), 1, [box[c] for c in free])
        K = -step + C * offs
        ok = True
        worst = 0.0
        for k in range(len(free)):
            kv = K[k, 0]
            lo, hi = float(kv.lower()), float(kv.upper())
            if not (-radius[k] < lo and hi < radius[k]):
                ok = False
            worst = max(worst, max(abs(lo), abs(hi)) / radius[k])
        if ok:
            break
        radius = np.maximum(radius * 4, np.array([max(abs(float(K[k, 0].lower())), abs(float(K[k, 0].upper()))) for k in range(len(free))]) * 2)
        if radius.max() > 1e-6:
            break
    if not ok:
        return dict(proved=False, mode="torus-krawczyk", reason="the Krawczyk operator does not map the box into itself (ratio %.2g)" % worst)
    # the exact rule has the offsets inside K; distance of the exact nodes from the stored ones
    rk = np.zeros(3 * N)
    for k, c in enumerate(free):
        kv = K[k, 0]
        rk[c] = max(abs(float(kv.lower())), abs(float(kv.upper())))
    du, dv, dw = rk[0::3], rk[1::3], rk[2::3]
    dist_x = 0.0
    for i in range(N):
        u, v = arb(float(U0[i])), arb(float(V0[i]))
        x, y, z = point(u, v)
        mis = math.sqrt(sum((float((c - arb(float(s))).abs_upper()) ) ** 2 for c, s in zip((x, y, z), Xf[i])))
        dist_x = max(dist_x, mis + (R + 1) * du[i] + dv[i] + 1e-300)
    dw_max = float(dw.max())
    pos = bool(float(Wf.min()) - dw_max > 0)
    return dict(proved=True, mode="torus-krawczyk", dist=float(np.nextafter(max(dist_x, dw_max) * (1 + 1e-9), INF)), pos=pos, neg=False,
                inside=True, outside=False, equations=M, unknowns=q, weights_proved="P" if pos else "?",
                quality_proved="PI" if pos else "?I", dx=float(dist_x), dw=float(dw_max))


def stored_residual(n, Xf, Wf):
    """Rigorous bound of max over all monomials x^a y^b z^c of degree <= n of |sum w x^a - integral| / (3^(a+b) * area), evaluated
    exactly (ball arithmetic) for the stored doubles."""
    from flint import arb, ctx
    ctx.prec = 200
    N = len(Wf)
    xs = [[arb(float(c)) for c in p] for p in Xf]
    ws = [arb(float(w)) for w in Wf]
    pw = [[[arb(1)] for _ in range(3)] for _ in range(N)]
    for i in range(N):
        for k in range(3):
            for _ in range(n):
                pw[i][k].append(pw[i][k][-1] * xs[i][k])
    pi2 = arb.pi() ** 2
    worst = 0.0
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                tot = arb(0)
                for i in range(N):
                    tot += ws[i] * pw[i][0][a] * pw[i][1][b] * pw[i][2][c]
                q = moment_over_pi2(a, b, c)
                d = (tot - arb(q.numerator) / q.denominator * pi2).abs_upper()
                worst = max(worst, float(d) / (3.0 ** (a + b) * AREA))
    return float(np.nextafter(worst * (1 + 1e-9) + 1e-300, INF))


def check(n, Xq, Wq):
    """(stored, exist) in the form of tools/verify_rigorous.py."""
    Xf = np.array([[float(c) for c in p] for p in Xq])
    Wf = np.array([float(w) for w in Wq])
    off = np.abs(np.sqrt((np.hypot(Xf[:, 0], Xf[:, 1]) - R) ** 2 + Xf[:, 2] ** 2) - 1.0).max()
    marg = -float(off)
    minw = min(Wq)
    quality = ("P" if minw > 0 else "N") + ("I" if marg >= -INSIDE_TOL else "O")
    base = dict(margin_exact=marg, minw_exact=float(minw), quality_exact=quality)
    try:
        ex = prove(n, Xq, Wq)
    except (ArithmeticError, ValueError, ZeroDivisionError) as e:
        ex = dict(proved=False, mode="torus-krawczyk", reason=str(e))
    if not ex.get("proved"):
        return dict(res_bound=INF, res_ok=False, **base), ex
    res = stored_residual(n, Xf, Wf)
    return dict(res_bound=res, res_ok=bool(res <= RES_TOL), **base), ex
