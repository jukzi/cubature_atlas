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


def prove_full(n, Xq, Wq, *, central=False):
    from flint import arb, arb_mat, ctx
    from scipy.linalg import qr
    ctx.prec = 200
    N = len(Wq)
    Xf = np.array([[float(c) for c in p] for p in Xq])
    Wf = np.array([float(w) for w in Wq])
    ang = np.array([angles(p) for p in Xf])
    # A centrally symmetric rule has automatic zero odd total-degree moments.
    exps = [e for e in basis(n) if not central or sum(e)%2==0]
    proof_mode = "torus-central-krawczyk" if central else "torus-krawczyk"
    M = len(exps)
    q = 3 * N
    if q < M:
        return dict(proved=False, mode=proof_mode, reason="more equations (%d) than unknowns (%d)" % (M, q))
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
        return dict(proved=False, mode=proof_mode, reason="Jacobian is numerically singular (condition %.1e)" % cond)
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
        return dict(proved=False, mode=proof_mode, reason="the Krawczyk operator does not map the box into itself (ratio %.2g)" % worst)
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
    neg = bool(float(Wf.min()) + dw_max < 0)
    wp = "P" if pos else ("N" if neg else "?")
    return dict(proved=True, mode=proof_mode, dist=float(np.nextafter(max(dist_x, dw_max) * (1 + 1e-9), INF)), pos=pos, neg=neg,
                inside=True, outside=False, equations=M, unknowns=q, weights_proved=wp,
                quality_proved=wp + "I", dx=float(dist_x), dw=float(dw_max))


def orbit_structure(Xf, Wf, ang):
    """Largest group D_m x Z2 (m = 8, 4, 2: rotations about the axis by 2 pi / m, the mirror u -> -u, the flip v -> -v) that maps the
    stored nodes onto nodes of the same weight, as (m, rep, node_map): node_map[i] = (rep index, su, k, sv) with
    u_i = su * u_rep + 2 pi k / m and v_i = sv * v_rep; and the frozen angles of the representatives (integers: u = kk pi / m, v = kk pi)."""
    N = len(Wf)
    tol = 1e-8
    twopi = 2 * math.pi

    def same(a, b):
        d = (a - b + math.pi) % twopi - math.pi
        return abs(d) < tol

    for m in (8, 4, 2):
        group = [(su, k, sv) for su in (1, -1) for k in range(m) for sv in (1, -1)]
        owner = [None] * N
        reps = []
        ok = True
        for i in range(N):
            if owner[i] is not None:
                continue
            reps.append(i)
            for g in group:
                u = g[0] * ang[i, 0] + twopi * g[1] / m
                v = g[2] * ang[i, 1]
                hit = [j for j in range(N) if same(ang[j, 0], u) and same(ang[j, 1], v) and abs(Wf[j] - Wf[i]) <= 1e-9 * max(1.0, abs(Wf[i]))]
                if not hit:
                    ok = False
                    break
                j = hit[0]
                if owner[j] is None:
                    owner[j] = (len(reps) - 1, g[0], g[1], g[2])
            if not ok:
                break
        if not ok:
            continue
        # a node whose class was assigned by an element is mapped by that element; the representative by the identity
        for r, i in enumerate(reps):
            owner[i] = (r, 1, 0, 1)
        frozen = []
        for r, i in enumerate(reps):
            fu = fv = None
            for g in group:
                u = g[0] * ang[i, 0] + twopi * g[1] / m
                v = g[2] * ang[i, 1]
                if same(u, ang[i, 0]) and same(v, ang[i, 1]):
                    if g[0] == -1:
                        fu = int(round(ang[i, 0] * m / math.pi))
                    if g[2] == -1:
                        fv = int(round(ang[i, 1] / math.pi))
            frozen.append((fu, fv))
        return m, reps, owner, frozen
    return None


def central_representatives(Xq, Wq):
    """Exact decimal antipodal pairs; return representatives and doubled masses.

    Central inversion preserves the torus and its surface measure. The
    quotient quadrature integrates all even monomials with doubled weights;
    odd moments vanish identically, not just numerically. Require a genuine
    bijection and exact matching of every stored weight.
    """
    lookup = {tuple(p): w for p,w in zip(Xq,Wq)}
    if len(lookup) != len(Wq):
        return None
    used, X, W = set(), [], []
    for p,w in lookup.items():
        if p in used:
            continue
        other = tuple(-x for x in p)
        if other == p or other in used or lookup.get(other) != w:
            return None
        X.append(list(p))
        W.append(2*w)
        used.update((p,other))
    return (X,W) if len(used)==len(Wq) else None


def prove(n, Xq, Wq):
    reps = central_representatives(Xq,Wq)
    if reps is not None:
        try:
            central = prove_full(n,*reps,central=True)
        except (ArithmeticError,ValueError,ZeroDivisionError,np.linalg.LinAlgError):
            central = {"proved":False}
        if central.get("proved"):
            return central
    ex = prove_full(n, Xq, Wq)
    if ex.get("proved"):
        return ex
    try:
        red = prove_orbits(n, Xq, Wq)
    except (ArithmeticError, ValueError, ZeroDivisionError, np.linalg.LinAlgError) as e:
        red = dict(proved=False, mode="torus-orbit-krawczyk", reason=str(e))
    if red.get("proved"):
        return red
    ex["orbit_reason"] = red.get("reason")
    return ex


def prove_orbits(n, Xq, Wq):
    """Krawczyk test in the space of symmetric rules.  The stored rule is invariant under a group G (see orbit_structure); the unknowns
    are the angles and the weight of one node per orbit.  The exactness of the rule for all monomials is the exactness for the
    G-invariant polynomials, whose number d is the dimension of the span of the moment vectors of all G-invariant rules; the test proves
    a square subsystem of r = rank equations in r unknowns, and r = d is checked numerically (the remaining equations are then
    combinations of the proven ones for every invariant rule)."""
    from flint import arb, arb_mat, ctx
    from scipy.linalg import qr
    ctx.prec = 200
    N = len(Wq)
    Xf = np.array([[float(c) for c in p] for p in Xq])
    Wf = np.array([float(w) for w in Wq])
    ang = np.array([angles(p) for p in Xf])
    st = orbit_structure(Xf, Wf, ang)
    if st is None:
        return dict(proved=False, mode="torus-orbit-krawczyk", reason="no symmetry group found")
    m, reps, owner, frozen = st
    exps = basis(n)
    M = len(exps)
    Ea = np.array(exps)
    scale_m = np.array([3.0 ** (a + b) for a, b, c in exps])
    R_ = len(reps)
    # reduced unknowns: (rep, 0 = u / 1 = v / 2 = w); frozen angles are constants
    base = np.zeros((R_, 3))
    cols = []
    for r, i in enumerate(reps):
        fu, fv = frozen[r]
        base[r, 0] = ang[i, 0] if fu is None else fu * math.pi / m
        base[r, 1] = ang[i, 1] if fv is None else fv * math.pi
        base[r, 2] = Wf[i]
        if fu is None:
            cols.append((r, 0))
        if fv is None:
            cols.append((r, 1))
        cols.append((r, 2))
    Q = len(cols)
    rep_of = np.array([o[0] for o in owner])
    su = np.array([o[1] for o in owner], dtype=float)
    kk = np.array([o[2] for o in owner], dtype=float)
    sv = np.array([o[3] for o in owner], dtype=float)

    def nodes_float(par):
        Uu = su * par[rep_of, 0] + 2 * math.pi * kk / m
        Vv = sv * par[rep_of, 1]
        return Uu, Vv, par[rep_of, 2]

    def f_float(par):
        U, V, W = nodes_float(par)
        r = R + np.cos(V)
        x, y, z = r * np.cos(U), r * np.sin(U), np.sin(V)
        return (np.array([np.sum(W * x ** a * y ** b * z ** c) for a, b, c in exps]) - target_f) / scale_m

    target_f = np.array([float(moment_over_pi2(*e)) * math.pi ** 2 for e in exps])

    def jac_float(par):
        U, V, W = nodes_float(par)
        r = R + np.cos(V)
        x, y, z = r * np.cos(U), r * np.sin(U), np.sin(V)
        dx = np.stack([-r * np.sin(U), -np.sin(V) * np.cos(U)], 1)
        dy = np.stack([r * np.cos(U), -np.sin(V) * np.sin(U)], 1)
        dz = np.stack([0 * U, np.cos(V)], 1)
        J = np.zeros((M, Q))
        sign = {0: su, 1: sv}
        for m_, e in enumerate(exps):
            val = x ** e[0] * y ** e[1] * z ** e[2]
            gx = e[0] * x ** max(e[0] - 1, 0) * y ** e[1] * z ** e[2]
            gy = e[1] * x ** e[0] * y ** max(e[1] - 1, 0) * z ** e[2]
            gz = e[2] * x ** e[0] * y ** e[1] * z ** max(e[2] - 1, 0)
            for c, (rr, t) in enumerate(cols):
                sel = rep_of == rr
                if t == 2:
                    J[m_, c] = val[sel].sum()
                else:
                    J[m_, c] = np.sum((W * (gx * dx[:, t] + gy * dy[:, t] + gz * dz[:, t]) * sign[t])[sel])
        return J / scale_m[:, None]

    J0 = jac_float(base)
    # dimension d of the space of moment vectors of the invariant rules
    rng = np.random.default_rng(1)
    samples = []
    f0 = f_float(base)
    for _ in range(2 * Q + 10):
        par = base.copy()
        for c, (rr, t) in enumerate(cols):
            par[rr, t] += rng.normal() * (0.3 if t < 2 else 0.3 * max(abs(base[rr, 2]), 1.0))
        samples.append(f_float(par) - f0)
    sv_d = np.linalg.svd(np.array(samples), compute_uv=False)
    d = int((sv_d > 1e-9 * sv_d[0]).sum())
    cs0 = np.abs(J0).max(axis=0)
    cs0[cs0 == 0] = 1.0
    sv_j = np.linalg.svd(J0 / cs0, compute_uv=False)
    rank = int((sv_j > 1e-9 * sv_j[0]).sum())
    if rank != d:
        return dict(proved=False, mode="torus-orbit-krawczyk", reason="rank of the symmetric Jacobian (%d) differs from the number of invariant equations (%d)" % (rank, d))
    _, _, pc = qr(J0 / cs0, pivoting=True)
    free = sorted(int(i) for i in pc[:rank])
    _, _, pr = qr((J0[:, free] / np.abs(J0[:, free]).max(axis=0)).T, pivoting=True)
    rows = sorted(int(i) for i in pr[:rank])
    Js = J0[np.ix_(rows, free)]
    rs = np.abs(Js).max(axis=1)
    rs[rs == 0] = 1.0
    cs = np.abs(Js / rs[:, None]).max(axis=0)
    cs[cs == 0] = 1.0
    Jn = Js / rs[:, None] / cs[None, :]
    cond = np.linalg.cond(Jn)
    if cond > 1e13:
        return dict(proved=False, mode="torus-orbit-krawczyk", reason="symmetric Jacobian is numerically singular (condition %.1e)" % cond)
    Yf = (np.linalg.inv(Jn) / cs[:, None]) / rs[None, :]
    pi2 = arb.pi() ** 2
    target = [arb(moment_over_pi2(*exps[k]).numerator) / moment_over_pi2(*exps[k]).denominator * pi2 for k in rows]
    colpos = {cols[c]: k for k, c in enumerate(free)}
    pi_a = arb.pi()
    shifts = [pi_a * 2 * int(kk[i]) / m for i in range(N)]

    def evaluate(offsets, want_jac):
        par = [[arb(float(base[r, t])) for t in range(3)] for r in range(R_)]
        for (rr, t), k in colpos.items():
            par[rr][t] = par[rr][t] + offsets[k]
        for r in range(R_):
            fu, fv = frozen[r]
            if fu is not None:
                par[r][0] = pi_a * fu / m
            if fv is not None:
                par[r][1] = pi_a * fv
        f = [-t for t in target]
        Jm = [[arb(0)] * len(free) for _ in rows] if want_jac else None
        for i in range(N):
            rr = int(rep_of[i])
            u = int(su[i]) * par[rr][0] + shifts[i]
            v = int(sv[i]) * par[rr][1]
            w = par[rr][2]
            x, y, z = point(u, v)
            rad = R + v.cos()
            dpt = {0: (-rad * u.sin(), rad * u.cos(), arb(0)), 1: (-v.sin() * u.cos(), -v.sin() * u.sin(), v.cos())}
            xp = [[arb(1)], [arb(1)], [arb(1)]]
            for k_, c in enumerate((x, y, z)):
                for _ in range(n):
                    xp[k_].append(xp[k_][-1] * c)
            for mi, mm in enumerate(rows):
                e = exps[mm]
                val = xp[0][e[0]] * xp[1][e[1]] * xp[2][e[2]]
                f[mi] += w * val
                if want_jac:
                    if (rr, 2) in colpos:
                        Jm[mi][colpos[(rr, 2)]] += val
                    gx = e[0] * xp[0][e[0] - 1] * xp[1][e[1]] * xp[2][e[2]] if e[0] else arb(0)
                    gy = e[1] * xp[0][e[0]] * xp[1][e[1] - 1] * xp[2][e[2]] if e[1] else arb(0)
                    gz = e[2] * xp[0][e[0]] * xp[1][e[1]] * xp[2][e[2] - 1] if e[2] else arb(0)
                    for t, sg in ((0, int(su[i])), (1, int(sv[i]))):
                        if (rr, t) in colpos:
                            d_ = dpt[t]
                            Jm[mi][colpos[(rr, t)]] += sg * w * (gx * d_[0] + gy * d_[1] + gz * d_[2])
        for mi, mm in enumerate(rows):
            inv = arb(1) / arb(float(scale_m[mm]))
            f[mi] = f[mi] * inv
            if want_jac:
                Jm[mi] = [v_ * inv for v_ in Jm[mi]]
        return f, Jm

    zero = [arb(0)] * len(free)
    f0a, _ = evaluate(zero, False)
    Y = arb_mat([[arb(float(v)) for v in row] for row in Yf])
    step = Y * arb_mat(len(rows), 1, f0a)
    s_mid = np.array([abs(float(step[k, 0].mid())) for k in range(len(free))])
    radius = np.maximum(s_mid * 4, 1e-15) * 2
    ok = False
    worst = float("inf")
    for attempt in range(6):
        box = [arb(0, float(radius[k])) for k in range(len(free))]
        f, Jb = evaluate(box, True)
        Jm = arb_mat(Jb)
        I = arb_mat(len(free), len(free), [1 if a == b else 0 for a in range(len(free)) for b in range(len(free))])
        C = I - Y * Jm
        K = -step + C * arb_mat(len(free), 1, box)
        ok = True
        worst = 0.0
        for k in range(len(free)):
            lo, hi = float(K[k, 0].lower()), float(K[k, 0].upper())
            if not (-radius[k] < lo and hi < radius[k]):
                ok = False
            worst = max(worst, max(abs(lo), abs(hi)) / radius[k])
        if ok:
            break
        radius = np.maximum(radius * 4, np.array([max(abs(float(K[k, 0].lower())), abs(float(K[k, 0].upper()))) for k in range(len(free))]) * 2)
        if radius.max() > 1e-6:
            break
    if not ok:
        return dict(proved=False, mode="torus-orbit-krawczyk", reason="the Krawczyk operator does not map the box into itself (ratio %.2g)" % worst)
    rk = np.zeros((R_, 3))
    for (rr, t), k in colpos.items():
        rk[rr, t] = max(abs(float(K[k, 0].lower())), abs(float(K[k, 0].upper())))
    dist_x = 0.0
    dw = np.array([rk[int(rep_of[i]), 2] for i in range(N)])
    for i in range(N):
        rr = int(rep_of[i])
        uu = arb(float(su[i] * base[rr, 0] + 2 * math.pi * kk[i] / m))
        vv = arb(float(sv[i] * base[rr, 1]))
        x, y, z = point(uu, vv)
        mis = math.sqrt(sum((float((c - arb(float(s))).abs_upper())) ** 2 for c, s in zip((x, y, z), Xf[i])))
        dist_x = max(dist_x, mis + (R + 1) * rk[rr, 0] + rk[rr, 1] + 1e-300)
    dw_max = float(dw.max())
    pos = bool(float(Wf.min()) - dw_max > 0)
    neg = bool(any(Wf[i] + dw[i] < 0 for i in range(N)))
    return dict(proved=True, mode="torus-orbit-krawczyk", dist=float(np.nextafter(max(dist_x, dw_max) * (1 + 1e-9), INF)), pos=pos, neg=neg,
                inside=True, outside=False, equations=rank, unknowns=len(free), weights_proved="P" if pos else ("N" if neg else "?"),
                quality_proved=("P" if pos else ("N" if neg else "?")) + "I", dx=float(dist_x), dw=float(dw_max))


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
    from surface_proof_scope import exterior_surface_reason
    reason = exterior_surface_reason("torus", n, quality)
    if reason:
        res = stored_residual(n, Xf, Wf)
        return dict(res_bound=res, res_ok=bool(res <= RES_TOL), **base), dict(
            proved=False, mode="torus-surface-scope", reason=reason)
    try:
        ex = prove(n, Xq, Wq)
    except (ArithmeticError, ValueError, ZeroDivisionError) as e:
        ex = dict(proved=False, mode="torus-krawczyk", reason=str(e))
    if not ex.get("proved"):
        return dict(res_bound=INF, res_ok=False, **base), ex
    res = stored_residual(n, Xf, Wf)
    return dict(res_bound=res, res_ok=bool(res <= RES_TOL), **base), ex
